#include "converter_native.hpp"

#include "ggml.h"
#include "gguf.h"
#include <zlib.h>

#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

namespace nemotron::converter::detail {
namespace {

constexpr const char* kPinnedSha256 =
    "210214ED94039BF6BFBB9A047C7FA289628DB75B103E2BF6381FA78285436A74";

struct ZipEntry {
    std::string name;
    std::uint16_t method = 0;
    std::uint32_t crc = 0;
    std::uint64_t offset = 0;
    std::uint64_t compressed_size = 0;
    std::uint64_t uncompressed_size = 0;
};

std::uint16_t le16(const unsigned char* p) {
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}
std::uint32_t le32(const unsigned char* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8)
         | (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}
std::uint64_t le64(const unsigned char* p) {
    std::uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
    return v;
}

void read_exact(std::ifstream& f, std::uint64_t offset, void* data, std::size_t size) {
    f.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!f.read(static_cast<char*>(data), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("Unexpected end of archive.");
    }
}

void read_exact_at(std::ifstream& f, void* data, std::size_t size) {
    if (!f.read(static_cast<char*>(data), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("Unexpected end of archive.");
    }
}

// ZIP local and central-directory parsing is intentionally bounded and
// supports stored entries only.  This is the representation used by Torch ZIP.
std::unordered_map<std::string, ZipEntry> scan_zip(std::ifstream& f) {
    f.seekg(0, std::ios::end);
    const std::uint64_t file_size = static_cast<std::uint64_t>(f.tellg());
    if (file_size > 4000000000ULL) throw std::runtime_error("Checkpoint archive exceeds bounded size.");
    if (file_size < 22) throw std::runtime_error("Not a valid ZIP checkpoint.");

    const std::uint64_t tail_start = file_size > 65557 ? file_size - 65557 : 0;
    f.seekg(static_cast<std::streamoff>(tail_start), std::ios::beg);
    std::vector<unsigned char> tail(static_cast<std::size_t>(file_size - tail_start));
    read_exact_at(f, tail.data(), tail.size());
    std::uint64_t eocd = file_size;
    for (std::uint64_t i = tail.size(); i >= 22; --i) {
        const std::size_t p = static_cast<std::size_t>(i - 22);
        if (tail[p] == 0x50 && tail[p+1] == 0x4b && tail[p+2] == 0x05 && tail[p+3] == 0x06) {
            eocd = tail_start + p;
            break;
        }
    }
    if (eocd == file_size) throw std::runtime_error("ZIP end-of-central-directory record not found.");

    unsigned char e[22];
    read_exact(f, eocd, e, sizeof(e));
    const std::uint16_t entries = le16(e + 10);
    std::uint32_t cd_size = le32(e + 12);
    std::uint32_t cd_offset = le32(e + 16);
    if (entries == 0xffff || cd_size == 0xffffffff || cd_offset == 0xffffffff)
        throw std::runtime_error("ZIP64 checkpoint is unsupported.");
    if (entries > 10000) throw std::runtime_error("ZIP contains too many entries.");

    std::unordered_map<std::string, ZipEntry> result;
    std::uint64_t p = cd_offset;
    for (std::uint16_t i = 0; i < entries; ++i) {
        unsigned char h[46];
        read_exact(f, p, h, sizeof(h));
        if (le32(h) != 0x02014b50) throw std::runtime_error("Malformed ZIP central directory.");
        const std::uint16_t method = le16(h + 10);
        const std::uint32_t unc = le32(h + 24);
        const std::uint32_t com = le32(h + 20);
        const std::uint16_t nl = le16(h + 28);
        const std::uint16_t xl = le16(h + 30);
        const std::uint16_t cl = le16(h + 32);
        const std::uint32_t local_offset = le32(h + 42);
        if (nl > 4096 || unc > 1000000000U)
            throw std::runtime_error("Unsafe ZIP entry metadata.");
        std::vector<char> name(nl);
        read_exact(f, p + 46, name.data(), nl);
        ZipEntry entry;
        entry.name.assign(name.begin(), name.end());
        entry.method = method;
        entry.crc = le32(h + 16);
        entry.offset = local_offset;
        entry.compressed_size = com;
        entry.uncompressed_size = unc;
        result.emplace(entry.name, entry);
        p += 46 + nl + xl + cl;
    }
    return result;
}

std::unordered_map<std::string, ZipEntry> scan_zip_at(std::ifstream& f,
                                                       std::uint64_t base,
                                                       std::uint64_t segment_size) {
    if(segment_size<22||segment_size>4000000000ULL)
        throw std::runtime_error("Checkpoint ZIP segment is outside safety bounds.");
    const std::uint64_t tail_start=segment_size>65557?segment_size-65557:0;
    std::vector<unsigned char> tail(static_cast<std::size_t>(segment_size-tail_start));
    read_exact(f,base+tail_start,tail.data(),tail.size());
    std::uint64_t eocd=segment_size;
    for(std::uint64_t i=tail.size();i>=22;--i){
        std::size_t p=static_cast<std::size_t>(i-22);
        if(tail[p]==0x50&&tail[p+1]==0x4b&&tail[p+2]==0x05&&tail[p+3]==0x06){
            eocd=tail_start+p;break;
        }
    }
    if(eocd==segment_size) throw std::runtime_error("ZIP end record not found.");
    unsigned char e[22];read_exact(f,base+eocd,e,sizeof(e));
    std::uint16_t entries=le16(e+10);std::uint32_t cd_size=le32(e+12),cd_offset=le32(e+16);
    if(entries==0xffff||cd_size==0xffffffff||cd_offset==0xffffffff||entries>10000)
        throw std::runtime_error("Unsupported ZIP central directory.");
    std::unordered_map<std::string,ZipEntry> result;
    std::uint64_t p=base+cd_offset;
    for(std::uint16_t i=0;i<entries;++i){
        unsigned char h[46];read_exact(f,p,h,sizeof(h));
        if(le32(h)!=0x02014b50) throw std::runtime_error("Malformed ZIP central directory.");
        std::uint16_t method=le16(h+10),nl=le16(h+28),xl=le16(h+30),cl=le16(h+32);
        std::uint32_t unc=le32(h+24),com=le32(h+20),local=le32(h+42);
        if(nl>4096||unc>1000000000U) throw std::runtime_error("Unsafe ZIP entry.");
        std::vector<char> name(nl);read_exact(f,p+46,name.data(),nl);
        ZipEntry z;z.name.assign(name.begin(),name.end());z.method=method;z.crc=le32(h+16);
        z.offset=base+local;z.compressed_size=com;z.uncompressed_size=unc;
        result.emplace(z.name,z);
        p+=46+nl+xl+cl;
    }
    return result;
}

std::vector<unsigned char> read_zip_entry(std::ifstream& f, const ZipEntry& entry, std::size_t max_size) {
    if (entry.method != 0) throw std::runtime_error("Unsupported compressed nested ZIP entry.");
    if (entry.uncompressed_size > max_size)
        throw std::runtime_error("ZIP entry exceeds safety bound.");
    unsigned char lh[30];
    read_exact(f, entry.offset, lh, sizeof(lh));
    if (le32(lh) != 0x04034b50) throw std::runtime_error("Malformed ZIP local entry.");
    const std::uint16_t nl = le16(lh + 26);
    const std::uint16_t xl = le16(lh + 28);
    std::vector<unsigned char> out(static_cast<std::size_t>(entry.uncompressed_size));
    read_exact(f, entry.offset + 30 + nl + xl, out.data(), out.size());
    return out;
}

std::uint64_t parse_tar_octal(const char* p, std::size_t n) {
    std::uint64_t value = 0;
    bool digits = false;
    for (std::size_t i = 0; i < n; ++i) {
        unsigned char c = static_cast<unsigned char>(p[i]);
        if (c == 0 || c == ' ') continue;
        if (c < '0' || c > '7') throw std::runtime_error("Malformed tar size.");
        digits = true;
        value = (value << 3) | (c - '0');
        if (value > 0xffffffffULL) throw std::runtime_error("Tar entry exceeds safety bound.");
    }
    if (!digits) return 0;
    return value;
}

struct TarEntry {
    std::uint64_t offset;
    std::uint64_t size;
};

std::unordered_map<std::string, TarEntry> scan_tar(std::ifstream& f) {
    f.seekg(0, std::ios::end);
    const std::uint64_t file_size = static_cast<std::uint64_t>(f.tellg());
    if (file_size < 1024 || file_size > 3200000000ULL)
        throw std::runtime_error("NeMo archive size is outside the pinned safety bounds.");
    std::unordered_map<std::string, TarEntry> entries;
    f.seekg(0, std::ios::beg);
    std::uint64_t pos = 0;
    while (pos + 512 <= file_size) {
        unsigned char h[512];
        read_exact(f, pos, h, sizeof(h));
        bool all_zero = true;
        for (unsigned char c : h) if (c != 0) { all_zero = false; break; }
        if (all_zero) break;
        const char* namep = reinterpret_cast<const char*>(h);
        std::size_t nl = 0;
        while (nl < 100 && namep[nl] != 0) ++nl;
        std::string name(namep, nl);
        if (name.size() >= 2 && name[0] == '.' && name[1] == '/') name.erase(0, 2);
        const std::uint64_t size = parse_tar_octal(reinterpret_cast<const char*>(h + 124), 12);
        const unsigned char type = h[156];
        if (type == 0 || type == '0') {
            if (name.size() > 4096 || entries.size() >= 64)
                throw std::runtime_error("Unsafe tar entry metadata.");
            entries.emplace(name, TarEntry{pos + 512, size});
        }
        pos += 512 + ((size + 511) / 512) * 512;
    }
    return entries;
}

std::vector<unsigned char> read_tar_entry(std::ifstream& f, const TarEntry& entry,
                                          std::size_t max_size) {
    if (entry.size > max_size) throw std::runtime_error("Tar entry exceeds safety bound.");
    std::vector<unsigned char> out(static_cast<std::size_t>(entry.size));
    read_exact(f, entry.offset, out.data(), out.size());
    return out;
}

void decompress_gzip(const std::filesystem::path& source,
                     const std::filesystem::path& destination) {
    gzFile gz=gzopen(source.string().c_str(),"rb");
    if(!gz) throw std::runtime_error("Cannot open gzip-compressed NeMo archive.");
    std::ofstream out(destination,std::ios::binary|std::ios::trunc);
    if(!out) {
        gzclose(gz);
        throw std::runtime_error("Cannot create temporary decompressed NeMo archive.");
    }
    char buffer[64*1024];
    std::uint64_t total=0;
    try {
        for(;;) {
            const int got=gzread(gz,buffer,sizeof(buffer));
            if(got<0) throw std::runtime_error("Cannot decompress NeMo archive.");
            if(got==0) break;
            total+=static_cast<std::uint64_t>(got);
            if(total>3200000000ULL)
                throw std::runtime_error("Decompressed NeMo archive exceeds safety bounds.");
            out.write(buffer,got);
            if(!out) throw std::runtime_error("Cannot write decompressed NeMo archive.");
        }
    } catch(...) {
        gzclose(gz);
        std::error_code ec;
        std::filesystem::remove(destination,ec);
        throw;
    }
    const int close_result=gzclose(gz);
    out.close();
    if(close_result!=Z_OK||out.fail())
        throw std::runtime_error("Cannot finish decompressed NeMo archive.");
}

std::uint32_t rotr32(std::uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }
std::string sha256_file(const std::filesystem::path& path) {
#ifdef _WIN32
    BCRYPT_ALG_HANDLE alg=nullptr;
    BCRYPT_HASH_HANDLE hash=nullptr;
    if(BCryptOpenAlgorithmProvider(&alg,BCRYPT_SHA256_ALGORITHM,nullptr,0)!=0)
        throw std::runtime_error("Cannot initialize native SHA-256.");
    std::ifstream f(path,std::ios::binary);
    if(!f){BCryptCloseAlgorithmProvider(alg,0);throw std::runtime_error("Cannot open file for SHA-256.");}
    ULONG hash_size=0, result_size=0;
    if(BCryptGetProperty(alg,BCRYPT_HASH_LENGTH,reinterpret_cast<PUCHAR>(&hash_size),sizeof(hash_size),&result_size,0)!=0){
        BCryptCloseAlgorithmProvider(alg,0);throw std::runtime_error("Cannot initialize native SHA-256.");
    }
    if(BCryptCreateHash(alg,&hash,nullptr,0,nullptr,0,BCRYPT_HASH_REUSABLE_FLAG)!=0){
        BCryptCloseAlgorithmProvider(alg,0);throw std::runtime_error("Cannot initialize native SHA-256.");
    }
    char buffer[64*1024];
    while(f){f.read(buffer,sizeof(buffer));std::streamsize got=f.gcount();if(got>0&&BCryptHashData(hash,reinterpret_cast<PUCHAR>(buffer),static_cast<ULONG>(got),0)!=0){
        BCryptDestroyHash(hash);BCryptCloseAlgorithmProvider(alg,0);throw std::runtime_error("SHA-256 hashing failed.");
    }}
    std::vector<unsigned char> digest(hash_size);
    if(BCryptFinishHash(hash,digest.data(),hash_size,0)!=0){
        BCryptDestroyHash(hash);BCryptCloseAlgorithmProvider(alg,0);throw std::runtime_error("SHA-256 finalization failed.");
    }
    BCryptDestroyHash(hash);BCryptCloseAlgorithmProvider(alg,0);
    std::ostringstream out;out<<std::hex<<std::setfill('0');
    for(unsigned char c:digest)out<<std::setw(2)<<static_cast<unsigned>(c);
    return out.str();
#else
    static const std::uint32_t k[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };
    std::uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                          0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open file for SHA-256.");
    std::array<unsigned char,64> block{}; std::uint64_t total=0; std::size_t used=0;
    auto process=[&](const unsigned char* b){
        std::uint32_t w[64]{};
        for (int i = 0; i < 16; ++i)
            w[i]=(b[4*i]<<24)|(b[4*i+1]<<16)|(b[4*i+2]<<8)|b[4*i+3];
        for (int i = 16; i < 64; ++i) {
            std::uint32_t s0 = rotr32(w[i-15],7)^rotr32(w[i-15],18)^(w[i-15]>>3);
            std::uint32_t s1 = rotr32(w[i-2],17)^rotr32(w[i-2],19)^(w[i-2]>>10);
            w[i]=w[i-16]+s0+w[i-7]+s1;
        }
        std::uint32_t a=h[0],b1=h[1],c=h[2],d=h[3],e=h[4],f1=h[5],g=h[6],hh=h[7];
        for (int i=0;i<64;++i) {
            std::uint32_t s1=rotr32(e,6)^rotr32(e,11)^rotr32(e,25);
            std::uint32_t ch=(e&f1)^((~e)&g);
            std::uint32_t t1=hh+s1+ch+k[i]+w[i];
            std::uint32_t s0=rotr32(a,2)^rotr32(a,13)^rotr32(a,22);
            std::uint32_t maj=(a&b1)^(a&c)^(b1&c);
            std::uint32_t t2=s0+maj;
            hh=g; g=f1; f1=e; e=d+t1; d=c; c=b1; b1=a; a=t1+t2;
        }
        h[0]+=a;h[1]+=b1;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f1;h[6]+=g;h[7]+=hh;
    };
    char buffer[64*1024];
    while(f){
        f.read(buffer,sizeof(buffer)); std::streamsize got=f.gcount();
        if(got<=0)break;
        total+=static_cast<std::uint64_t>(got);
        for(std::streamsize i=0;i<got;++i){
            block[used++]=static_cast<unsigned char>(buffer[i]);
            if(used==64){process(block.data());used=0;}
        }
    }
    block[used++]=0x80;
    if(used>56){while(used<64)block[used++]=0;process(block.data());used=0;}
    while(used<56)block[used++]=0;
    std::uint64_t bits=total*8;
    for(int i=7;i>=0;--i){block[56+i]=static_cast<unsigned char>(bits);bits>>=8;}
    process(block.data());
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (std::uint32_t v : h) out << std::setw(8) << v;
    return out.str();
#endif
}

struct ModelConfig {
    std::uint32_t d_model=1024, n_layers=24, n_heads=8, d_ff=4096;
    std::uint32_t conv_kernel=9, subsample=8, subsample_channels=256, feat_in=128;
    std::uint32_t pe_max_len=5000, vocab_size=8192, pred_hidden=640, pred_layers=2, joint_dim=640;
    std::uint32_t sample_rate=16000, n_fft=512;
    std::uint32_t max_symbols=10;
};

ModelConfig parse_config(const std::vector<unsigned char>& bytes) {
    ModelConfig c;
    std::string s(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    auto require = [&](const char* key, std::uint32_t expected) {
        std::regex re(std::string(R"((^|\r?\n)[ \t]*)") + key + R"(:[ \t]*([0-9]+))");
        std::smatch m;
        if (!std::regex_search(s, m, re)) throw std::runtime_error(std::string("Missing pinned config key: ") + key);
        std::uint32_t v = static_cast<std::uint32_t>(std::stoul(m[2].str()));
        if (v != expected) throw std::runtime_error(std::string("Pinned config value mismatch: ") + key);
    };
    require("d_model",1024); require("n_layers",24); require("n_heads",8);
    require("conv_kernel_size",9); require("subsampling_factor",8);
    require("subsampling_conv_channels",256); require("feat_in",128);
    require("vocab_size",13087); require("num_classes",13087);
    require("sample_rate",16000); require("n_fft",512); require("features",128);
    require("pred_hidden",640); require("pred_rnn_layers",2); require("joint_hidden",640);
    require("max_symbols",10); require("num_prompts",128);

    if (s.find("_target_: nemo.collections.asr.modules.RNNTDecoder") == std::string::npos ||
        s.find("prompt_dictionary:") == std::string::npos ||
        s.find("att_context_size:") == std::string::npos)
        throw std::runtime_error("Not the pinned Nemotron 3.5 ASR 0.6B configuration.");
    return c;
}

std::vector<std::string> parse_vocab(const std::vector<unsigned char>& bytes) {
    if (bytes.size() > 200000) throw std::runtime_error("Tokenizer vocab exceeds safety bound.");
    std::string s(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    std::vector<std::string> pieces;
    std::istringstream stream(s);
    std::string line;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto score = line.find('\t');
        if (score != std::string::npos) line.resize(score);
        pieces.push_back(line);
    }
    if (pieces.size() != 13087) throw std::runtime_error("Pinned tokenizer must contain exactly 13087 pieces.");
    return pieces;
}

std::uint64_t read_varint(const std::vector<unsigned char>& bytes,
                          std::size_t& pos) {
    std::uint64_t value=0;
    for(unsigned shift=0;shift<70;shift+=7) {
        if(pos>=bytes.size()) throw std::runtime_error("Truncated protobuf varint.");
        const unsigned char c=bytes[pos++];
        value|=static_cast<std::uint64_t>(c&0x7f)<<shift;
        if((c&0x80)==0) return value;
    }
    throw std::runtime_error("Malformed protobuf varint.");
}

void skip_protobuf_field(const std::vector<unsigned char>& bytes,
                         std::size_t& pos,unsigned wire) {
    if(wire==0) {
        read_varint(bytes,pos);
    } else if(wire==1) {
        if(pos>bytes.size()||bytes.size()-pos<8)
            throw std::runtime_error("Truncated protobuf fixed64.");
        pos+=8;
    } else if(wire==2) {
        const std::uint64_t len=read_varint(bytes,pos);
        if(len>bytes.size()-pos)
            throw std::runtime_error("Truncated protobuf length-delimited field.");
        pos+=static_cast<std::size_t>(len);
    } else if(wire==5) {
        if(pos>bytes.size()||bytes.size()-pos<4)
            throw std::runtime_error("Truncated protobuf fixed32.");
        pos+=4;
    } else {
        throw std::runtime_error("Unsupported protobuf wire type.");
    }
}

std::string parse_sentencepiece_piece(const std::vector<unsigned char>& bytes,
                                      std::size_t begin,std::size_t size) {
    const std::size_t end=begin+size;
    std::size_t pos=begin;
    while(pos<end) {
        const std::uint64_t key=read_varint(bytes,pos);
        const unsigned field=static_cast<unsigned>(key>>3);
        const unsigned wire=static_cast<unsigned>(key&7);
        if(field==1&&wire==2) {
            const std::uint64_t len=read_varint(bytes,pos);
            if(len>end-pos) throw std::runtime_error("Truncated SentencePiece piece.");
            const std::string piece(reinterpret_cast<const char*>(bytes.data()+pos),
                                    static_cast<std::size_t>(len));
            pos+=static_cast<std::size_t>(len);
            return piece;
        }
        skip_protobuf_field(bytes,pos,wire);
        if(pos>end) throw std::runtime_error("SentencePiece piece exceeds message.");
    }
    throw std::runtime_error("SentencePiece piece field is missing.");
}

std::vector<std::string> parse_sentencepiece_model(
    const std::vector<unsigned char>& bytes) {
    if(bytes.size()>1000000)
        throw std::runtime_error("SentencePiece model exceeds safety bound.");
    std::vector<std::string> pieces;
    std::size_t pos=0;
    while(pos<bytes.size()) {
        const std::uint64_t key=read_varint(bytes,pos);
        const unsigned field=static_cast<unsigned>(key>>3);
        const unsigned wire=static_cast<unsigned>(key&7);
        if(field==1&&wire==2) {
            const std::uint64_t len=read_varint(bytes,pos);
            if(len>bytes.size()-pos)
                throw std::runtime_error("Truncated SentencePiece model.");
            pieces.push_back(parse_sentencepiece_piece(bytes,pos,
                                                       static_cast<std::size_t>(len)));
            pos+=static_cast<std::size_t>(len);
        } else {
            skip_protobuf_field(bytes,pos,wire);
        }
    }
    if(pieces.size()!=13087)
        throw std::runtime_error("Pinned SentencePiece model must contain exactly 13087 pieces.");
    return pieces;
}

std::string base64_encode(const std::vector<unsigned char>& bytes) {
    static constexpr char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string result;
    result.reserve(((bytes.size() + 2) / 3) * 4);
    for (std::size_t i = 0; i < bytes.size(); i += 3) {
        const std::uint32_t a = bytes[i];
        const std::uint32_t b = i + 1 < bytes.size() ? bytes[i + 1] : 0;
        const std::uint32_t c = i + 2 < bytes.size() ? bytes[i + 2] : 0;
        const std::uint32_t value = (a << 16) | (b << 8) | c;
        result.push_back(alphabet[(value >> 18) & 0x3f]);
        result.push_back(alphabet[(value >> 12) & 0x3f]);
        result.push_back(i + 1 < bytes.size() ? alphabet[(value >> 6) & 0x3f] : '=');
        result.push_back(i + 2 < bytes.size() ? alphabet[value & 0x3f] : '=');
    }
    return result;
}

struct PickleValue {
    enum class Kind { none, mark, string, integer, boolean, global, tuple, dictionary, storage, tensor };
    Kind kind = Kind::none;
    std::string text;
    std::string storage_type;
    std::int64_t integer = 0;
    bool boolean = false;
    std::vector<PickleValue> tuple;
    std::uint64_t storage_size = 0;
    std::uint64_t root_offset = 0;
    std::vector<std::uint64_t> shape;
    std::vector<std::int64_t> stride;
};

struct TensorMeta {
    std::string name;
    std::string storage_key;
    std::string storage_type;
    std::uint64_t storage_size = 0;
    std::uint64_t root_offset = 0;
    std::vector<std::uint64_t> shape;
    std::vector<std::int64_t> stride;
};

PickleValue pop(std::vector<PickleValue>& s) {
    if (s.empty()) throw std::runtime_error("Malformed pickle stack.");
    PickleValue v = std::move(s.back());
    s.pop_back();
    return v;
}

std::vector<TensorMeta> parse_pytorch_pickle(const std::vector<unsigned char>& bytes) {
    std::vector<PickleValue> stack, memo(256);
    std::vector<TensorMeta> tensors;
    const unsigned char* p = bytes.data();
    const unsigned char* end = p + bytes.size();
    auto require = [&](std::size_t n) { if (static_cast<std::size_t>(end-p) < n) throw std::runtime_error("Truncated pickle."); };
    auto read_u32 = [&]() -> std::uint32_t {
        require(4); std::uint32_t v=le32(p); p+=4; return v;
    };
    auto tuple_from_top = [&](std::size_t count) {
        if (stack.size() < count) throw std::runtime_error("Malformed pickle tuple.");
        PickleValue v;
        v.kind = PickleValue::Kind::tuple;
        v.tuple.insert(v.tuple.end(), stack.end() - static_cast<std::ptrdiff_t>(count), stack.end());
        stack.erase(stack.end() - static_cast<std::ptrdiff_t>(count), stack.end());
        stack.push_back(std::move(v));
    };
    auto tensor_meta = [&](const PickleValue& key, const PickleValue& value) {
        if (key.kind != PickleValue::Kind::string || value.kind != PickleValue::Kind::tensor)
            return;
        TensorMeta t;
        t.name = key.text;
        t.storage_key = value.text;
        t.storage_type = value.storage_type;
        t.storage_size = value.storage_size;
        t.root_offset = value.root_offset;
        t.shape = value.shape;
        t.stride = value.stride;
        tensors.push_back(std::move(t));
    };

    while (p < end) {
        unsigned char op=*p++;
        switch(op) {
        case 0x80: require(1); if (*p++ != 2) throw std::runtime_error("Unsupported pickle protocol."); break;
        case 0x28: { PickleValue v; v.kind=PickleValue::Kind::mark; stack.push_back(std::move(v)); break; }
        case 0x29: { PickleValue v; v.kind=PickleValue::Kind::tuple; stack.push_back(std::move(v)); break; }
        case 0x63: {
            auto nl=std::find(p,end,'\n'); if(nl==end) throw std::runtime_error("Malformed GLOBAL.");
            std::string mod(reinterpret_cast<const char*>(p),static_cast<std::size_t>(nl-p)); p=nl+1;
            auto nl2=std::find(p,end,'\n'); if(nl2==end) throw std::runtime_error("Malformed GLOBAL.");
            std::string name(reinterpret_cast<const char*>(p),static_cast<std::size_t>(nl2-p)); p=nl2+1;
            if (!((mod=="collections"&&name=="OrderedDict")||(mod=="torch"&&name=="FloatStorage")||
                  (mod=="torch"&&name=="LongStorage")||(mod=="torch._utils"&&name=="_rebuild_tensor_v2")))
                throw std::runtime_error("Forbidden pickle global.");
            PickleValue v; v.kind=PickleValue::Kind::global; v.text=mod+" "+name; stack.push_back(std::move(v)); break;
        }
        case 0x58: {
            require(4); std::uint32_t n=le32(p); p+=4; require(n);
            PickleValue v; v.kind=PickleValue::Kind::string; v.text.assign(reinterpret_cast<const char*>(p),n); p+=n;
            stack.push_back(std::move(v)); break;
        }
        case 0x71: case 0x72: {
            std::uint32_t idx;
            if (op == 0x71) { require(1); idx = *p++; }
            else idx = read_u32();
            if (stack.empty() || idx >= 65536) throw std::runtime_error("Invalid pickle memo index.");
            if (idx >= memo.size()) memo.resize(static_cast<std::size_t>(idx) + 1);
            memo[idx]=stack.back();
            break;
        }
        case 0x68: { require(1); unsigned idx=*p++; if(idx>=memo.size()) throw std::runtime_error("Invalid BINGET."); stack.push_back(memo[idx]); break; }
        case 0x6a: {
            std::uint32_t idx=read_u32();
            if(idx>=memo.size()) throw std::runtime_error("Invalid LONG_BINGET.");
            stack.push_back(memo[idx]);
            break;
        }
        case 0x4b: { require(1); PickleValue v; v.kind=PickleValue::Kind::integer; v.integer=*p++; stack.push_back(std::move(v)); break; }
        case 0x4d: { require(2); std::uint16_t n=le16(p); p+=2; PickleValue v; v.kind=PickleValue::Kind::integer; v.integer=n; stack.push_back(std::move(v)); break; }
        case 0x4a: { require(4); std::uint32_t n=le32(p); p+=4; PickleValue v; v.kind=PickleValue::Kind::integer; v.integer=static_cast<std::int32_t>(n); stack.push_back(std::move(v)); break; }
        case 0x89: { PickleValue v; v.kind=PickleValue::Kind::boolean; v.boolean=false; stack.push_back(std::move(v)); break; }
        case 0x7d: { PickleValue v; v.kind=PickleValue::Kind::dictionary; stack.push_back(std::move(v)); break; }
        case 0x51: {
            PickleValue persistent = pop(stack);
            if (persistent.kind != PickleValue::Kind::tuple || persistent.tuple.size() != 5 ||
                persistent.tuple[0].kind != PickleValue::Kind::string ||
                persistent.tuple[0].text != "storage" ||
                persistent.tuple[1].kind != PickleValue::Kind::global ||
                persistent.tuple[2].kind != PickleValue::Kind::string ||
                persistent.tuple[3].kind != PickleValue::Kind::string ||
                persistent.tuple[4].kind != PickleValue::Kind::integer ||
                persistent.tuple[4].integer < 0 ||
                (persistent.tuple[1].text != "torch FloatStorage" &&
                 persistent.tuple[1].text != "torch LongStorage") ||
                persistent.tuple[3].text != "cuda:0")
                throw std::runtime_error("Unsupported PyTorch persistent storage reference.");
            PickleValue v;
            v.kind = PickleValue::Kind::storage;
            v.text = persistent.tuple[2].text;
            v.storage_type = persistent.tuple[1].text;
            v.storage_size = static_cast<std::uint64_t>(persistent.tuple[4].integer);
            if (v.storage_size > 100000000ULL)
                throw std::runtime_error("PyTorch storage exceeds safety bound.");
            stack.push_back(std::move(v));
            break;
        }
        case 0x85: case 0x86: case 0x87: {
            tuple_from_top(op==0x85?1:(op==0x86?2:3));
            break;
        }
        case 0x74: {
            auto mark=std::find_if(stack.rbegin(),stack.rend(),[](const PickleValue& v){return v.kind==PickleValue::Kind::mark;});
            if(mark==stack.rend()) throw std::runtime_error("Malformed pickle MARK.");
            std::size_t idx=static_cast<std::size_t>(std::distance(stack.begin(),mark.base())-1);
            PickleValue v; v.kind=PickleValue::Kind::tuple;
            v.tuple.insert(v.tuple.end(),stack.begin()+static_cast<std::ptrdiff_t>(idx+1),stack.end());
            stack.erase(stack.begin()+static_cast<std::ptrdiff_t>(idx),stack.end());
            stack.push_back(std::move(v)); break;
        }
        case 0x52: {
            if(stack.size()<2) throw std::runtime_error("Malformed REDUCE.");
            PickleValue args=pop(stack), callable=pop(stack);
            if(callable.kind!=PickleValue::Kind::global) throw std::runtime_error("Unexpected REDUCE callable.");
            if(callable.text=="torch._utils _rebuild_tensor_v2") {
                if(args.kind!=PickleValue::Kind::tuple||args.tuple.size()!=6 ||
                   args.tuple[0].kind!=PickleValue::Kind::storage ||
                   args.tuple[1].kind!=PickleValue::Kind::integer ||
                   args.tuple[1].integer<0 ||
                   args.tuple[2].kind!=PickleValue::Kind::tuple ||
                   args.tuple[3].kind!=PickleValue::Kind::tuple)
                    throw std::runtime_error("Malformed tensor rebuild.");
                PickleValue v; v.kind=PickleValue::Kind::tensor;
                v.text=args.tuple[0].text;
                v.storage_type=args.tuple[0].storage_type;
                v.storage_size=args.tuple[0].storage_size;
                v.root_offset=static_cast<std::uint64_t>(args.tuple[1].integer);
                for(const auto& x:args.tuple[2].tuple) {
                    if(x.kind!=PickleValue::Kind::integer||x.integer<0)
                        throw std::runtime_error("Invalid tensor dimension.");
                    v.shape.push_back(static_cast<std::uint64_t>(x.integer));
                }
                for(const auto& x:args.tuple[3].tuple) {
                    if(x.kind!=PickleValue::Kind::integer||x.integer<0)
                        throw std::runtime_error("Invalid tensor stride.");
                    v.stride.push_back(x.integer);
                }
                if(v.shape.size()!=v.stride.size())
                    throw std::runtime_error("Invalid tensor shape or strides.");
                stack.push_back(std::move(v));
            } else if(callable.text=="collections OrderedDict") {
                if(args.kind!=PickleValue::Kind::tuple||!args.tuple.empty())
                    throw std::runtime_error("Unexpected OrderedDict constructor arguments.");
                PickleValue v; v.kind=PickleValue::Kind::dictionary; stack.push_back(std::move(v));
            } else throw std::runtime_error("Forbidden pickle REDUCE.");
            break;
        }
        case 0x73: {
            if(stack.size()<3) throw std::runtime_error("Malformed SETITEM.");
            PickleValue value=pop(stack), key=pop(stack), dictionary=pop(stack);
            if(dictionary.kind!=PickleValue::Kind::dictionary)
                throw std::runtime_error("Malformed pickle dictionary item.");
            tensor_meta(key,value);
            stack.push_back(std::move(dictionary));
            break;
        }
        case 0x75: {
            auto mark=std::find_if(stack.rbegin(),stack.rend(),[](const PickleValue& v){return v.kind==PickleValue::Kind::mark;});
            if(mark==stack.rend()) throw std::runtime_error("Malformed pickle SETITEMS.");
            std::size_t idx=static_cast<std::size_t>(std::distance(stack.begin(),mark.base())-1);
            if(idx==0||stack[idx-1].kind!=PickleValue::Kind::dictionary||
               ((stack.size()-idx-1)%2)!=0)
                throw std::runtime_error("Malformed pickle dictionary contents.");
            for(std::size_t i=idx+1;i+1<stack.size();i+=2)
                tensor_meta(stack[i],stack[i+1]);
            stack.erase(stack.begin()+static_cast<std::ptrdiff_t>(idx),stack.end());
            break;
        }
        case 0x62:
            if(stack.size()<2) throw std::runtime_error("Malformed pickle BUILD.");
            pop(stack);
            break;
        case 0x2e: p=end; break;
        default: throw std::runtime_error(std::string("Forbidden or unsupported pickle opcode: 0x")+std::to_string(op));
        }
        if(stack.size()>5000) throw std::runtime_error("Pickle stack exceeds safety bound.");
    }

    if (tensors.size()!=657)
        throw std::runtime_error("Pinned state-dict tensor count mismatch.");
    return tensors;
}

void write_u32(std::ofstream& f,std::uint32_t v){f.write(reinterpret_cast<const char*>(&v),4);}
void write_u64(std::ofstream& f,std::uint64_t v){f.write(reinterpret_cast<const char*>(&v),8);}
void write_i32(std::ofstream& f,std::int32_t v){f.write(reinterpret_cast<const char*>(&v),4);}
void write_f32(std::ofstream& f,float v){f.write(reinterpret_cast<const char*>(&v),4);}
void write_string(std::ofstream& f,const std::string& s){write_u64(f,s.size());f.write(s.data(),s.size());}

struct GgufTensor {
    std::string name;
    std::vector<std::uint64_t> shape;
    std::uint32_t type=0;
    std::uint64_t size=0;
    std::uint64_t offset=0;
};

bool skip_name(const std::string& n) {
    return n=="preprocessor.featurizer.window" ||
           (n.size()>=20&&n.compare(n.size()-20,20,".num_batches_tracked")==0) ||
           n.rfind("spec_augmentation.",0)==0 ||
           n.rfind("ctc_loss.",0)==0 || n.rfind("wer.",0)==0 || n.rfind("loss.",0)==0 ||
           n=="encoder.pos_enc.pe";
}

std::string remap_name(const std::string& n) {
    if(n=="preprocessor.featurizer.fb") return "preprocessor.fb";
    static const std::regex lstm(R"(^(.*\.lstm)\.(weight|bias)_(ih|hh)_l(\d+)$)");
    std::smatch m;
    if(std::regex_match(n,m,lstm))
        return m[1].str()+"."+m[3].str()+"_l"+m[4].str()+"."+m[2].str();
    return n;
}

bool is_linear(const std::string& n) {
    static const std::vector<std::regex> ps={
        std::regex(R"(encoder\.layers\.\d+\.(self_attn\.linear_(q|k|v|pos|out)|feed_forward[12]\.linear[12])\.weight)"),
        std::regex(R"(encoder\.pre_encode\.out\.weight)"),
        std::regex(R"(decoder\.prediction\.dec_rnn\.lstm\.(ih|hh)_l\d+\.(weight))"),
        std::regex(R"(joint\.enc\.weight)"),std::regex(R"(joint\.pred\.weight)"),
        std::regex(R"(joint\.joint_net\.2\.weight)"),
        std::regex(R"(encoder\.layers\.\d+\.conv\.pointwise_conv[12]\.weight)")
    };
    for(const auto& p:ps) if(std::regex_match(n,p)) return true;
    return false;
}
bool is_f16(const std::string& n) {
    static const std::regex conv(R"(^(encoder\.layers\.\d+\.conv\.depthwise_conv|encoder\.pre_encode\.conv\.\d+)\.weight)");
    static const std::regex embed(R"(decoder\.prediction\.embed\.weight)");
    static const std::regex pointwise(R"(encoder\.layers\.\d+\.conv\.pointwise_conv[12]\.weight)");
    return std::regex_match(n,conv)||std::regex_match(n,embed)||std::regex_match(n,pointwise);
}

std::vector<float> read_tensor_f32(std::ifstream& ckpt,
                                   const std::unordered_map<std::string,ZipEntry>& zip,
                                   const TensorMeta& tm) {
    if(tm.storage_type!="torch FloatStorage")
        throw std::runtime_error("Unsupported tensor storage type: "+tm.name);
    std::string entry_name="model_weights/data/"+tm.storage_key;
    auto it=zip.find(entry_name);
    if(it==zip.end()) throw std::runtime_error("Missing state-dict storage: "+tm.storage_key);
    const ZipEntry& e=it->second;
    if(e.method!=0||e.compressed_size!=e.uncompressed_size)
        throw std::runtime_error("Compressed tensor storage is unsupported.");
    if(e.uncompressed_size>1000000000ULL||e.uncompressed_size%sizeof(float)!=0||
       tm.storage_size>100000000ULL||e.uncompressed_size!=tm.storage_size*sizeof(float))
        throw std::runtime_error("Tensor storage size does not match checkpoint metadata.");
    unsigned char lh[30]; read_exact(ckpt,e.offset,lh,sizeof(lh));
    if(le32(lh)!=0x04034b50) throw std::runtime_error("Malformed tensor ZIP local entry.");
    const std::uint16_t nl=le16(lh+26), xl=le16(lh+28);
    std::uint64_t data_offset=e.offset+30+nl+xl;
    std::uint64_t count=1;
    for(std::uint64_t d:tm.shape) {
        if(d==0||count>100000000ULL/d)
            throw std::runtime_error("Tensor element count exceeds safety bound.");
        count*=d;
    }
    if(tm.shape.size()!=tm.stride.size())
        throw std::runtime_error("Tensor shape and stride dimensions do not match.");
    std::vector<float> storage(static_cast<std::size_t>(e.uncompressed_size/4));
    read_exact(ckpt,data_offset,storage.data(),storage.size()*4);
    std::vector<float> out(static_cast<std::size_t>(count));
    std::vector<std::uint64_t> pos(tm.shape.size(),0);
    for(std::uint64_t i=0;i<count;++i) {
        std::uint64_t linear=0;
        std::uint64_t tmp=i;
        for(std::size_t axis=0;axis<tm.shape.size();++axis) {
            std::size_t a=tm.shape.size()-1-axis;
            pos[a]=tmp%tm.shape[a]; tmp/=tm.shape[a];
        }
        std::int64_t storage_index=static_cast<std::int64_t>(tm.root_offset);
        for(std::size_t a=0;a<tm.shape.size();++a) {
            if(tm.stride[a]<0||tm.stride[a]>static_cast<std::int64_t>(storage.size()))
                throw std::runtime_error("Tensor stride is outside storage bounds.");
            storage_index+=static_cast<std::int64_t>(pos[a])*tm.stride[a];
        }
        if(storage_index<0||static_cast<std::uint64_t>(storage_index)>=storage.size())
            throw std::runtime_error("Tensor storage index is out of bounds.");
        out[static_cast<std::size_t>(i)] = storage[static_cast<std::size_t>(storage_index)];
    }
    return out;
}

struct TemporaryFileCleanup {
    std::filesystem::path path;
    ~TemporaryFileCleanup() {
        std::error_code ec;
        std::filesystem::remove(path,ec);
    }
};

struct QuantizationCleanup {
    explicit QuantizationCleanup(ggml_type type) { ggml_quantize_init(type); }
    ~QuantizationCleanup() { ggml_quantize_free(); }
};

// Public API is retained below; implementation details stay in this TU.
} // namespace

NativeConversionResult convert_nemo_native(const std::filesystem::path& source,
                                           const std::filesystem::path& output) {
    std::error_code ec;
    if(!std::filesystem::is_regular_file(source,ec)||ec)
        throw std::runtime_error("Source must be a regular NeMo archive.");
    if(output.extension()!= ".gguf")
        throw std::runtime_error("Output must use the .gguf extension.");
    const bool output_exists=std::filesystem::exists(output,ec);
    if(ec) throw std::runtime_error("Cannot inspect output path.");
    if(output_exists)
        throw std::runtime_error("Output exists; the native converter preserves existing files.");

    std::string sha=sha256_file(source);
    std::transform(sha.begin(),sha.end(),sha.begin(),[](unsigned char c){return static_cast<char>(std::toupper(c));});
    if(sha!=kPinnedSha256)
        throw std::runtime_error("Source SHA-256 "+sha+" does not match pinned official Nemotron 3.5 ASR 0.6B.");
    const auto output_dir=output.parent_path().empty()?std::filesystem::current_path():output.parent_path();
    if(!output.parent_path().empty()) {
        std::filesystem::create_directories(output.parent_path(),ec);
        if(ec) throw std::runtime_error("Cannot create output directory.");
    }

    std::filesystem::path archive_path=source;
    struct ArchiveCleanup {
        std::filesystem::path path;
        ~ArchiveCleanup() {
            if(!path.empty()) {
                std::error_code ignored;
                std::filesystem::remove(path,ignored);
            }
        }
    } archive_cleanup;
    {
        std::ifstream probe(source,std::ios::binary);
        unsigned char magic[2]{};
        if(!probe.read(reinterpret_cast<char*>(magic),2))
            throw std::runtime_error("Cannot inspect NeMo archive.");
        if(magic[0]==0x1f&&magic[1]==0x8b) {
            archive_path=output_dir/(".nemotron-"+
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".tar");
            archive_cleanup.path=archive_path;
            decompress_gzip(source,archive_path);
        }
    }

    std::ifstream nemo(archive_path,std::ios::binary);
    if(!nemo) throw std::runtime_error("Cannot open NeMo archive.");
    auto tar=scan_tar(nemo);
    auto find=[&](const std::string& name,std::size_t max){
        auto it=tar.find(name); if(it==tar.end()) throw std::runtime_error("Missing pinned NeMo entry: "+name);
        return read_tar_entry(nemo,it->second,max);
    };
    auto config=find("model_config.yaml",300000);
    auto vocab_bytes=find("c8ead90c911846569df4738620acfc0f_vocab.txt",200000);
    auto tokenizer_model=find("427ad33c6285472cb01c3eb843d2309d_tokenizer.model",500000);
    parse_config(config);
    (void)vocab_bytes;
    auto vocab=parse_sentencepiece_model(tokenizer_model);
    auto ckpt_it=tar.find("model_weights.ckpt");
    if(ckpt_it==tar.end()) throw std::runtime_error("Missing pinned NeMo entry: model_weights.ckpt");
    if(ckpt_it->second.size!=2552386187ULL)
        throw std::runtime_error("Pinned model_weights.ckpt size mismatch.");
    auto& ckpt=ckpt_it->second;
    auto zip=scan_zip_at(nemo,ckpt.offset,ckpt.size);
    auto dp=zip.find("model_weights/data.pkl");
    if(dp==zip.end()) throw std::runtime_error("Missing model_weights/data.pkl.");
    auto pickle=read_zip_entry(nemo,dp->second,1000000);
    auto tensors=parse_pytorch_pickle(pickle);

    struct GMeta { std::string key; std::uint32_t type; std::string s; std::vector<uint32_t> a32; std::vector<std::string> as; float f=0; std::int32_t i32=0; bool b=false; };
    std::vector<GMeta> kv;
    auto addstr=[&](const char* k,const std::string& v){GMeta m;m.key=k;m.type=8;m.s=v;kv.push_back(std::move(m));};
    auto addu32=[&](const char* k,std::uint32_t v){GMeta m;m.key=k;m.type=4;m.f=static_cast<float>(v);kv.push_back(std::move(m));};
    auto addarr=[&](const char* k,const std::vector<std::uint32_t>& v){GMeta m;m.key=k;m.type=9;m.a32=v;kv.push_back(std::move(m));};
    auto addf=[&](const char* k,float v){GMeta m;m.key=k;m.type=6;m.f=v;kv.push_back(std::move(m));};
    auto addi32=[&](const char* k,std::int32_t v){GMeta m;m.key=k;m.type=5;m.i32=v;kv.push_back(std::move(m));};
    auto addbool=[&](const char* k,bool v){GMeta m;m.key=k;m.type=7;m.b=v;kv.push_back(std::move(m));};

    addstr("general.architecture","asr");addstr("general.name","nemotron-3.5-asr-streaming-0.6b");addstr("asr.head_type","rnnt");
    addu32("general.file_type",7);
    addu32("asr.encoder.d_model",1024);addu32("asr.encoder.n_layers",24);addu32("asr.encoder.n_heads",8);
    addu32("asr.encoder.d_ff",4096);addu32("asr.encoder.conv_kernel_size",9);
    addu32("asr.encoder.subsampling_factor",8);addu32("asr.encoder.subsampling_conv_channels",256);
    addu32("asr.encoder.feat_in",128);addu32("asr.encoder.pos_emb_max_len",5000);
    addbool("asr.encoder.xscaling",false);addbool("asr.encoder.use_bias",false);
    addstr("asr.encoder.q8_layout","block_q8_0");addstr("asr.encoder.qkv_q8_layout","block_q8_0");
    addbool("asr.encoder.cache_supported",true);
    addu32("asr.encoder.train_left_ctx",56);addu32("asr.encoder.train_right_ctx",3);
    addi32("asr.encoder.offline_left_ctx",56);addi32("asr.encoder.offline_right_ctx",3);
    addstr("asr.encoder.conv_norm","layer_norm");addstr("asr.encoder.conv_context","causal");
    addstr("asr.encoder.att_context_style","chunked_limited");
    addu32("asr.preprocessor.sample_rate",16000);addf("asr.preprocessor.window_size",0.025f);
    addf("asr.preprocessor.window_stride",0.01f);addu32("asr.preprocessor.n_fft",512);
    addu32("asr.preprocessor.features",128);addstr("asr.preprocessor.normalize","NA");
    addf("asr.preprocessor.preemph",0.97f);addf("asr.preprocessor.dither",1e-5f);
    addbool("asr.preprocessor.stft_center_window",true);addbool("asr.preprocessor.hann_periodic",false);
    addbool("asr.preprocessor.mask_invalid_frames",true);
    addu32("asr.rnnt.vocab_size",13088);addu32("asr.rnnt.blank_id",13087);
    addu32("asr.rnnt.pred_embed_dim",640);addu32("asr.rnnt.pred_hidden",640);
    addu32("asr.rnnt.pred_num_layers",2);addu32("asr.rnnt.joint_dim",640);
    addu32("asr.rnnt.max_symbols_per_step",10);addu32("asr.rnnt.num_prompts",128);
    GMeta prompts;prompts.key="asr.rnnt.prompt_dictionary";prompts.type=9;
    prompts.as={
        "en-US:0","en:0","en-GB:1","enGB:1","es-ES:2","esES:2","es-US:3","es:3",
        "zh-CN:4","zh-ZH:4","zh-TW:5","hi-IN:6","hi:6","hi-HI:6","ar-AR:7","ar:7",
        "fr-FR:8","fr:8","de-DE:9","de:9","ja-JP:10","ja-JA:10","ru-RU:11","ru:11",
        "pt-BR:12","pt-PT:13","pt:13","ko-KR:14","ko:14","ko-KO:14","it-IT:15","it:15",
        "nl-NL:16","nl:16","pl-PL:17","pl:17","tr-TR:18","tr:18","uk-UA:19","uk:19",
        "ro-RO:20","ro:20","el-GR:21","el:21","cs-CZ:22","cs:22","hu-HU:23","hu:23",
        "sv-SE:24","sv:24","da-DK:25","da:25","fi-FI:26","fi:26","no-NO:27","no:27",
        "nb-NO:103","nb:103","nn-NO:104","nn:104","sk-SK:28","sk:28","hr-HR:29","hr:29",
        "bg-BG:30","bg:30","lt-LT:31","lt:31","et-EE:60","et:60","lv-LV:61","lv:61",
        "sl-SI:62","sl:62","th-TH:32","vi-VN:33","id-ID:34","ms-MY:35","bn-IN:36",
        "ur-PK:37","fa-IR:38","ta-IN:39","te-IN:40","mr-IN:41","gu-IN:42","kn-IN:43",
        "ml-IN:44","si-LK:45","ne-NP:46","km-KH:47","sw-KE:48","am-ET:49","ha-NG:50",
        "zu-ZA:51","yo-NG:52","ig-NG:53","af-ZA:54","rw-RW:55","so-SO:56","ny-MW:57",
        "ln-CD:58","or-KE:59","he-IL:64","ku-TR:65","az-AZ:66","ka-GE:67","hy-AM:68",
        "uz-UZ:69","tg-TJ:70","ky-KG:71","qu-PE:80","ay-BO:81","gn-PY:82","nah-MX:83",
        "mi-NZ:96","haw-US:97","sm-WS:98","to-TO:99","fr-CA:100","mt-MT:102","auto:101"
    };
    kv.push_back(std::move(prompts));
    addstr("asr.tokenizer.type","sentencepiece_bpe");
    GMeta toks;toks.key="asr.tokenizer.vocab";toks.type=9;toks.as=vocab;kv.push_back(std::move(toks));
    addstr("asr.tokenizer.spm_model",base64_encode(tokenizer_model));

    std::vector<GgufTensor> gt;
    GgufTensor pe;pe.name="encoder.pos_enc.pe";pe.shape={1024,9999};pe.type=0;
    pe.size=static_cast<std::uint64_t>(9999*1024)*4;gt.push_back(pe);
    std::unordered_set<std::string> tensor_names{pe.name};
    std::uint64_t planned_offset=pe.size;
    for(const auto& tm:tensors) {
        if(skip_name(tm.name)) continue;
        if(tm.storage_type!="torch FloatStorage")
            throw std::runtime_error("Unsupported tensor storage type: "+tm.name);
        std::string dst=remap_name(tm.name);
        if(!tensor_names.insert(dst).second)
            throw std::runtime_error("Duplicate tensor name in checkpoint: "+dst);
        std::vector<std::uint64_t> shape=tm.shape;
        if(dst=="preprocessor.fb"&&shape.size()==3&&shape.front()==1)
            shape.erase(shape.begin());
        if(shape.size()==3&&shape.back()==1&&dst.rfind("encoder.layers.",0)==0&&dst.find(".conv.pointwise_conv")!=std::string::npos)
            shape.pop_back();
        GgufTensor g;g.name=dst;
        g.shape.assign(shape.rbegin(),shape.rend());
        if(is_linear(dst)&&!is_f16(dst)) g.type=8;
        else if(is_f16(dst)) g.type=1;
        else g.type=0;
        std::uint64_t count=1;
        for(auto d:shape) {
            if(d==0||count>100000000ULL/d)
                throw std::runtime_error("Tensor shape exceeds safety bounds: "+dst);
            count*=d;
        }
        if(g.type==8) {
            std::uint64_t nper=shape.empty()?count:shape.back();
            if(nper==0||nper%32!=0)
                throw std::runtime_error("Q8_0 row is not block-aligned: "+dst);
            std::uint64_t nrows=count/nper;
            g.size=nrows*(nper/32)*34;
        }
        else if(g.type==1) g.size=count*2;
        else g.size=count*4;
        planned_offset=(planned_offset+31)&~31ULL;
        g.offset=planned_offset;
        planned_offset+=g.size;
        gt.push_back(std::move(g));
    }
    if(gt.size()!=657)
        throw std::runtime_error("Pinned Nemotron tensor manifest count mismatch.");

    const auto temp=output_dir/("."+output.stem().string()+".tmp-"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".gguf");
    TemporaryFileCleanup temp_cleanup{temp};
    std::ofstream out(temp,std::ios::binary|std::ios::trunc);
    if(!out) throw std::runtime_error("Cannot create temporary GGUF.");
    out.write("GGUF",4);write_u32(out,3);write_u64(out,gt.size());write_u64(out,kv.size());
    for(const auto& m:kv){
        write_string(out,m.key);write_u32(out,m.type);
        if(m.type==8) write_string(out,m.s);
        else if(m.type==4) write_u32(out,static_cast<std::uint32_t>(m.f));
        else if(m.type==5) write_i32(out,m.i32);
        else if(m.type==6) write_f32(out,m.f);
        else if(m.type==7) out.put(m.b?1:0);
        else if(m.type==9){
            if(!m.a32.empty()){write_u32(out,4);write_u64(out,m.a32.size());for(auto v:m.a32)write_u32(out,v);}
            else {write_u32(out,8);write_u64(out,m.as.size());for(const auto&v:m.as)write_string(out,v);}
        }
    }
    std::uint64_t data_offset=static_cast<std::uint64_t>(out.tellp());
    for(auto& g:gt){
        write_string(out,g.name);write_u32(out,static_cast<std::uint32_t>(g.shape.size()));
        for(std::uint64_t d:g.shape) write_u64(out,d);
        write_u32(out,g.type);write_u64(out,g.offset);
    }
    std::uint64_t pos=static_cast<std::uint64_t>(out.tellp());
    data_offset=pos;
    while((data_offset%32)!=0){out.put('\0');++data_offset;}

    // Analytical positional encoding: 9999 x 1024 F32.
    const std::uint32_t d_model=1024,max_len=5000;
    std::vector<float> pef(static_cast<std::size_t>(9999ULL*d_model));
    for(std::uint32_t r=0;r<9999;++r){
        const float position=static_cast<float>(static_cast<std::int32_t>(max_len)-1-static_cast<std::int32_t>(r));
        for(std::uint32_t d=0;d<d_model;++d){
            std::uint32_t even=d-(d%2);
            float div=std::exp(-std::log(10000.0f)*even/d_model);
            pef[r*d_model+d]=(d%2==0)?std::sin(position*div):std::cos(position*div);
        }
    }
    out.write(reinterpret_cast<const char*>(pef.data()),pef.size()*4);

    QuantizationCleanup quantization_cleanup(GGML_TYPE_Q8_0);
    for(const auto& tm:tensors){
        if(skip_name(tm.name)) continue;
        if(tm.storage_type!="torch FloatStorage")
            throw std::runtime_error("Unsupported tensor storage type: "+tm.name);
        std::string dst=remap_name(tm.name);
        std::vector<std::uint64_t> logical=tm.shape;
        if(dst=="preprocessor.fb"&&logical.size()==3&&logical.front()==1)
            logical.erase(logical.begin());
        if(logical.size()==3&&logical.back()==1&&dst.rfind("encoder.layers.",0)==0&&dst.find(".conv.pointwise_conv")!=std::string::npos)
            logical.pop_back();
        auto src=read_tensor_f32(nemo,zip,tm);
        std::uint64_t expected_elements=1;
        for(std::uint64_t d:logical) expected_elements*=d;
        if(src.size()!=expected_elements)
            throw std::runtime_error("Tensor element count does not match output shape: "+dst);
        if(std::any_of(src.begin(),src.end(),[](float v){return !std::isfinite(v);}))
            throw std::runtime_error("Tensor contains a non-finite value: "+dst);
        if(is_linear(dst)&&!is_f16(dst)){
            std::uint64_t count=src.size();
            std::uint64_t nper=logical.empty()?count:logical.back();
            if(nper==0||nper%32!=0)
                throw std::runtime_error("Q8_0 row is not block-aligned: "+dst);
            std::uint64_t nrows=count/nper;
            std::uint64_t bytes=(nrows*(nper/32)*34);
            std::vector<unsigned char> q(bytes);
            const std::size_t written=ggml_quantize_chunk(GGML_TYPE_Q8_0,src.data(),q.data(),0,
                static_cast<int64_t>(nrows),static_cast<int64_t>(nper),nullptr);
            if(written!=bytes) throw std::runtime_error("Q8_0 quantizer returned an unexpected tensor size: "+dst);
            while((out.tellp()%32)!=0)out.put('\0');
            out.write(reinterpret_cast<const char*>(q.data()),q.size());
        }else if(is_f16(dst)){
            std::vector<std::uint16_t> q(src.size());
            ggml_fp32_to_fp16_row(src.data(), q.data(), static_cast<int>(src.size()));
            while((out.tellp()%32)!=0)out.put('\0');
            out.write(reinterpret_cast<const char*>(q.data()),q.size()*2);
        }else{
            while((out.tellp()%32)!=0)out.put('\0');
            out.write(reinterpret_cast<const char*>(src.data()),src.size()*4);
        }
    }
    while((out.tellp()%32)!=0)out.put('\0');
    out.flush();
    if(!out) throw std::runtime_error("Failed while writing temporary GGUF.");
    out.close();
    if(out.fail()) throw std::runtime_error("Failed to close temporary GGUF.");

    const std::uint64_t expected_size=data_offset+((planned_offset+31)&~31ULL);
    const std::uint64_t actual_size=std::filesystem::file_size(temp,ec);
    if(ec||actual_size!=expected_size)
        throw std::runtime_error("Temporary GGUF size does not match its tensor manifest.");
    gguf_init_params verify_params{};
    verify_params.no_alloc=true;
    gguf_context* verified=gguf_init_from_file(temp.string().c_str(),verify_params);
    if(!verified) throw std::runtime_error("GGUF reader rejected the converted model.");
    gguf_free(verified);

    const std::string output_sha=sha256_file(temp);

#ifdef _WIN32
    const DWORD move_flags=MOVEFILE_WRITE_THROUGH;
    if(!MoveFileExW(temp.c_str(),output.c_str(),move_flags))
        throw std::runtime_error("Cannot atomically publish converted GGUF (Windows error "+
                                 std::to_string(GetLastError())+").");
#else
    std::filesystem::rename(temp,output,ec);
    if(ec) throw std::runtime_error("Cannot atomically publish converted GGUF: "+ec.message());
#endif

    NativeConversionResult result;
    result.converted=true;
    result.message="Native Nemotron RNNT conversion complete: "+
        std::filesystem::absolute(output).string()+" ("+
        std::to_string(actual_size)+" bytes, sha256 "+output_sha+")";
    return result;
}

} // namespace nemotron::converter::detail
