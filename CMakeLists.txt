cmake_minimum_required(VERSION 3.10)
project(test_vp C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

# Release 빌드 기본값
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# OpenCV 4 탐색
find_package(OpenCV 4 REQUIRED)
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV include: ${OpenCV_INCLUDE_DIRS}")

# 실행 파일 (VPE 모델: ieve_vpe_model.c + ieve_vpe_weights.h)
add_executable(test_vp
    test_vp.cpp
    ieve_vpe_model.c
)

target_include_directories(test_vp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(test_vp
    ${OpenCV_LIBS}
    m          # math (Linux/GCC 필요, MSVC는 무시됨)
)

# MSVC: 경고 수준 설정 / 4305(double→float 잘림) 억제
if(MSVC)
    target_compile_options(test_vp PRIVATE /W3 /wd4305 /wd4244)
endif()

# 빌드 후 src/, result/ 폴더를 exe 옆에 생성
add_custom_command(TARGET test_vp POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_vp>/src"
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_vp>/result"
    COMMENT "src/ result/ 폴더 생성"
)
