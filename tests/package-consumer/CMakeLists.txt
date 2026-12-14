cmake_minimum_required(VERSION 3.21)
project(NemotronASRConsumer LANGUAGES CXX)

find_package(NemotronASR CONFIG REQUIRED)

add_executable(nemotron-consumer main.cpp)
target_link_libraries(nemotron-consumer PRIVATE Nemotron::ASR Nemotron::Converter)
