# Jetson Nano · YOLOv8n 플라스틱 컵 검출

## Python으로 실행하기

기본 실행 파일은 `main.py`다. Jetson Nano의 Ubuntu 20.04, Python 3.8.10, TensorRT 8.0.1.6, CUDA 10.2 환경을 기준으로 한다. TensorRT 바인딩은 기존 사용자의 `~/.local/lib/python3.8/site-packages`에 설치되어 있으므로 해당 계정으로 실행한다. CUDA Runtime의 메모리 할당과 복사는 Python 표준 라이브러리 ctypes를 통해 호출한다. PyCUDA, PyTorch, C++ 빌드는 필요 없다.

### 1. 설치 확인

기존 TensorRT import가 성공한 터미널에서 아래 명령을 실행한다. 모델이나 카메라 없이 GPU 메모리 왕복 복사를 검사한다.

```bash
cd ~/topst_project/tracking_bottles/falling
python3 main.py --check
```

마지막 줄이 `CUDA device 0 memory round-trip OK`이면 엔진 생성으로 넘어간다. 이 검사는 엔진 빌드나 실제 추론까지 검증하지 않는다. 현재 확인된 NumPy 1.18.5와 OpenCV 4.8.0을 그대로 쓴다.

- TensorRT import가 실패하면 가상환경을 종료하고 `/usr/bin/python3 -c "import tensorrt; print(tensorrt.__file__)"`로 확인한다. sudo로 Python을 실행하지 않는다. 현재 보드의 Python 3.8은 NVIDIA 저장소의 Python 3.6용 python3-libnvinfer 패키지와 맞지 않는다.
- CUDA 런타임이 로드되지 않으면 `ldconfig -p | grep libcudart`와 `ls /usr/local/cuda/lib64/libcudart.so*`를 확인한다. 해당 경로에 파일이 있으면 `export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"` 후 재시도한다.
- 가상환경은 선택 사항이다. `python3 -m venv --system-site-packages .venv-jetson`으로 만들고 활성화 후 `python main.py --check`를 다시 실행한다. requirements.txt는 NumPy만 지정하며 TensorRT와 OpenCV는 보드의 설치본을 사용한다.

### 2. FP16 엔진 생성

main.py 옆에 `build_engine.sh`와 `cup_v8n_320.onnx`를 둔다. ONNX는 Git에서 제외되므로 배포 ZIP에서 복사한다. 기존에 같은 Jetson에서 동일 모델로 만든 엔진이 있으면 재사용할 수 있다.

```bash
bash build_engine.sh 320
ls -lh cup_v8n_320_fp16.engine
```

### 3. 검출 시작

```bash
# 기본 USB 카메라
python3 main.py --source 0 --show

# 녹화 영상으로 시험
python3 main.py --video sample.mp4 --show

# 640 입력 모델 비교
bash build_engine.sh 640
python3 main.py --engine cup_v8n_640_fp16.engine --source 0 --show

# 로컬 모의 테스트
python3 -m unittest -v test_falling
```

그래픽 화면이 없는 SSH 환경에서는 --show를 생략한다. `--conf 0.25`, `--iou 0.45`, `--roi 80 60 480 360`을 지원한다. CSI는 Argus 및 GStreamer 지원이 필요하며 아래 예시에서 실행 파일만 `python3 main.py`로 바꾼다. 종료는 q 또는 Ctrl+C다.

---

# 선택 사항 · C++ 실행

`cup_detection`은 C++14, TensorRT 8.0.1, CUDA 10.2, OpenCV 4를 사용한다. 대상 보드는 Jetson Nano Developer Kit(L4T R32.6.1, aarch64)다. 현재 보드의 Ubuntu 20.04와 Python 3.8을 그대로 유지한다. 이 빌드에는 Python, PyCUDA, `python3-libnvinfer` 또는 가상환경이 필요 없다.

사용자의 `best.pt`에서 내보낸 단일 클래스 `plastic cup` 모델을 사용한다. 기본 입력은 320×320이다. 추적이나 낙하 판정 없이 프레임별 컵 위치, 신뢰도, 개수와 처리 FPS를 표시한다.

## 1. Jetson에서 개발 도구 확인

명령은 저장소의 `falling/` 또는 배포 ZIP을 푼 폴더에서 실행한다. Git에서 받은 프로젝트라면 다음 경로를 사용한다.

```bash
cd ~/topst_project/tracking_bottles/falling
head -1 /etc/nv_tegra_release
dpkg -l | grep -E 'nvinfer|nvonnxparser'
ls /usr/include/aarch64-linux-gnu/NvInferRuntime.h /usr/local/cuda/include/cuda_runtime_api.h
ls /usr/src/tensorrt/bin/trtexec
g++ --version
cmake --version
pkg-config --modversion opencv4
```

JetPack의 TensorRT 런타임과 개발 파일, ONNX 파서, trtexec 및 CUDA 개발 파일을 사용한다. 이미 설치된 구성은 유지한다. OpenCV가 pkg-config에서 보이지 않아도 CMake가 OpenCVConfig.cmake를 찾으면 된다. 컴파일러, CMake, OpenCV 헤더가 없다면 아래에서 필요한 항목만 설치한다.

```bash
sudo apt update
sudo apt install build-essential cmake pkg-config libopencv-dev
```

현재 OS는 JetPack 4.6 기본 이미지와 구성이 다르다. apt가 CUDA, TensorRT 또는 NVIDIA 드라이버를 제거하거나 교체하겠다고 표시하면 중단하고 패키지 출처를 확인한다. Python 버전을 바꾸거나 Pi용 패키지를 설치할 필요가 없다.

## 2. C++ 빌드와 테스트

```bash
mkdir -p build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DENABLE_TENSORRT=ON
cmake --build . -- -j2
ctest --output-on-failure
cd ..
./build/cup_detection --help
```

CMake가 TensorRT 경로를 찾지 못하는 경우 `dpkg -L libnvinfer-dev`로 확인한 경로를 `-DTRT_INCLUDE_DIR=...` 및 `-DTRT_LIBRARY=.../libnvinfer.so`로 지정한다. CUDA 경로는 `-DCUDA_ROOT=/usr/local/cuda-10.2`처럼 지정할 수 있다. 메모리가 부족하면 -j1로 빌드한다.

## 3. TensorRT 엔진 만들기

배포 ZIP의 `cup_v8n_320.onnx`와 `cup_v8n_640.onnx`를 CMakeLists.txt 옆에 둔다. Git은 모델을 포함하지 않는다. Git으로 코드만 받은 경우 기존 Mac 프로젝트의 falling 폴더에서 다음 명령으로 모델을 보낼 수 있다. JETSON_IP를 실제 주소로 바꾼다.

```bash
scp cup_v8n_320.onnx cup_v8n_640.onnx jetson@JETSON_IP:~/topst_project/tracking_bottles/falling/
```

Jetson에서 우선 320 엔진을 만든다. trtexec가 엔진을 생성하고 벤치마크까지 성공하면 결과를 아래 이름으로 저장한다.

```bash
bash build_engine.sh 320
ls -lh cup_v8n_320_fp16.engine
```

640으로 비교하려면 `bash build_engine.sh 640`을 추가로 실행한다. 입력은 RGB NCHW, 배치 1, 고정 해상도다. 엔진 내부의 FP16 연산을 허용하며 입출력은 trtexec 기본값인 선형 FP32를 유지한다. 출력은 중심 x, 중심 y, 너비, 높이, 클래스 점수의 5채널이다. COCO 모델이나 NMS 내장 모델은 지원하지 않는다.

| 모델 | 엔진 | 출력 |
|---|---|---|
| cup_v8n_320.onnx | cup_v8n_320_fp16.engine | 1×5×2100 |
| cup_v8n_640.onnx | cup_v8n_640_fp16.engine | 1×5×8400 |

엔진은 사용할 Jetson에서 생성한다. 보드나 TensorRT 버전, 가중치가 바뀌면 다시 빌드한다. 신뢰하는 엔진만 실행한다. ONNX 파서가 실패하면 `cup_v8n_320_build.log`의 첫 오류와 레이어 이름을 확인한다. 모델은 opset 12로 내보냈으며 실제 TensorRT 8.0.1 파서 호환성은 보드에서 확인해야 한다.

## 4. 실행

먼저 직접 촬영한 영상이나 USB 카메라로 확인한다. 아래 명령은 모두 falling 폴더 기준이다. 화면이 없는 SSH 터미널에서는 `--show`를 생략한다.

```bash
# sample.mp4는 직접 준비한 영상으로 교체
./build/cup_detection --video sample.mp4 --show

# USB 카메라 0번
./build/cup_detection --source 0 --show

# 640 엔진으로 같은 영상 비교
./build/cup_detection --engine cup_v8n_640_fp16.engine --video sample.mp4 --show

# 원본 좌표에서 관심 영역만 잘라 검출 및 표시
./build/cup_detection --source 0 --roi 80 60 480 360 --conf 0.25 --iou 0.45 --show
```

- `--source`는 장치 번호, 파일 경로 또는 GStreamer 파이프라인이다. 기본값은 0이며 `--video`도 같은 옵션이다.
- `--engine` 또는 `--model`에는 trtexec가 만든 엔진 경로를 준다. 기본값은 현재 폴더의 `cup_v8n_320_fp16.engine`이다.
- `--roi X Y W H`는 원본 픽셀 단위다. 영역 밖은 검출하지 않는다. 기본값은 전체 영상이다.
- `--conf`는 점수 하한이고 `--iou`는 겹친 상자를 제거할 NMS 기준이다.
- q, Esc, Ctrl+C로 종료한다. 검출 프레임 수와 검출된 프레임별 최고 점수 평균이 출력된다. 미검출 프레임은 평균에서 제외되고 오검출도 집계되므로 정답률과 다르다.

### CSI 카메라

IMX708은 현재 L4T에 맞는 센서 드라이버가 필요하다. [RidgeRun의 Jetson Nano 공개 패치](https://github.com/RidgeRun/NVIDIA-Jetson-IMX708-RPIV3)는 JetPack 4.6.4용이다. R32.6.1에서의 호환성은 확인되지 않았다. Argus와 OpenCV GStreamer 지원을 확인한 경우 다음과 같이 실행한다.

```bash
gst-inspect-1.0 nvarguscamerasrc
./build/cup_detection --show --source 'nvarguscamerasrc sensor-id=0 ! nvvidconv ! video/x-raw,width=640,height=480,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false'
```

## 5. 성능 비교와 개발용 테스트

표시 FPS는 최근 최대 10개 프레임 처리 간격 기준이다. 같은 영상과 임계값을 사용해 검출 누락, 오검출과 FPS를 함께 비교한다. 순수 엔진 성능은 아래 명령으로 따로 확인하고 다른 터미널에서 `tegrastats`를 실행한다.

```bash
/usr/src/tensorrt/bin/trtexec --loadEngine=cup_v8n_320_fp16.engine --duration=30
```

OpenCV 개발 라이브러리만 있는 PC에서는 다음 명령으로 전처리, 좌표 복원, 신뢰도 필터, NMS를 검증한다. 이 설정은 GPU 실행 파일을 생성하지 않는다.

```bash
mkdir -p build-cpu
cd build-cpu
cmake .. -DENABLE_TENSORRT=OFF
cmake --build .
ctest --output-on-failure
```

기존 Python 코드와 의존성은 별도로 보존한다. 원본 best.pt에서 ONNX를 재생성하려면 [이전 가이드 5절](docs/python-legacy.md#5-onnx가-없는-경우에만-mac-또는-학습-pc에서-변환)을 참고한다. [NVIDIA JetPack 4.6](https://developer.nvidia.com/embedded/jetpack-sdk-46)과 [TensorRT 8.0 trtexec](https://github.com/NVIDIA/TensorRT/tree/release/8.0/samples/trtexec)도 참고할 수 있다.
