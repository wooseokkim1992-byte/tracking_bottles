# Jetson Nano · TensorRT 물병과 컵 검출

## Python 실행

Jetson Nano에서 Python 3.8, TensorRT 8.0.1.6, CUDA 10.2, PyCUDA 2022.2.2, OpenCV 4.8을 사용한다. 기존 `.venv-jetson`과 2클래스 엔진이 있으면 다시 설치하거나 빌드할 필요가 없다.

```bash
cd ~/topst_project/tracking_bottles/falling
source .venv-jetson/bin/activate
export LD_PRELOAD="/usr/lib/aarch64-linux-gnu/libgomp.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
python main.py --source 0 --show
```

- 화면이 없는 SSH 세션에서는 `--show`를 생략한다. 창에서 `q` 또는 터미널에서 Ctrl+C로 종료한다.
- `--source`에는 USB 카메라 번호, GStreamer 문자열 또는 영상 파일 경로를 지정한다. `--video`도 같은 옵션이다.
- 기본 모델은 `yolov8n_2class_320_fp16.engine`이다. `--engine`으로 다른 해상도의 엔진을 선택할 수 있다. 입력은 고정 크기 `[1,3,H,W]`, 출력은 `[1,6,N]`이며 중심 좌표, 너비, 높이, 물병 점수, 컵 점수 순이다. 단일 클래스용 `cup_v8n_320_fp16.engine`과 80클래스 모델은 호환되지 않는다.
- 기본 설정은 `--conf 0.25 --iou 0.45`이다. `--roi 80 60 480 360`처럼 관심 영역의 x, y, 너비, 높이를 지정하면 이 영역만 표시하고 검출한다.

## 스레드 간 데이터 전달

```text
메인 스레드 (OpenCV)                      추론 스레드 (GPU 0)
캡처 → ID와 수신 시각 기록 → 대기 프레임 → 처리 프레임
                                          ↓ 전처리
                                          ↓ CUDA 복사 및 TensorRT execute_v2
                                          ↓ 결과 복사 및 클래스별 NMS
화면 표시 ← 박스 합성 ← 최근 결과 읽기 ← 원본 ID, 시각, 박스, 소요 시간 게시
```

- 더블 버퍼는 처리 중인 프레임과 가장 최근 대기 프레임의 참조를 보관한다. 처리 중에 입력이 들어오면 대기 프레임만 교체한다. 대기 중인 추론 스레드는 Condition 신호로 깨어난다. GPU 처리 중에는 프레임 잠금을 잡지 않는다.
- CUDA 컨텍스트와 TensorRT 엔진은 추론 스레드가 생성하고 해제한다. GPU 호출은 이 스레드 안에서 동기적으로 실행한다. 카메라는 결과 잠금을 즉시 얻지 못하면 직전 결과를 재사용한다. 화면에는 별도 복사본을 그린다.
- 카메라와 스트림은 최신 입력을 우선한다. 로컬 영상 파일은 비교를 위해 매 프레임의 추론이 끝난 후 표시한다. 파일 입력 FPS에는 추론 대기 시간이 포함된다.
- Frame은 현재 입력 번호, ID는 검출 원본 번호다. Camera FPS는 입력 속도, Infer FPS는 추론 완료 속도다. Time은 전처리부터 후처리까지 걸린 시간이고 Age는 원본 프레임을 읽은 후 경과 시간이다. Objects는 현재 표시한 박스 개수다.
- 원본과 표시 프레임이 다르면 박스가 이동하는 물체보다 늦을 수 있다. 기본 `--max-age-ms 250`을 넘기면 박스를 숨긴다. 결과가 계속 보이지 않으면 Age와 Time을 확인한다. 값을 크게 하면 오래된 박스가 남는다. 낙하 판정이나 추적은 포함하지 않는다.
- 종료 요약은 실제로 추론한 프레임만 집계한다. 빠른 움직임은 건너뛸 수 있어 녹화 파일로 검출 성능을 별도로 확인하는 것이 좋다.

## 환경 점검 및 테스트

새 환경은 보드의 OpenCV와 TensorRT를 쓸 수 있도록 `python3 -m venv --system-site-packages .venv-jetson`으로 만든다. 활성화 후 필요한 경우에만 `python -m pip install -r requirements.txt`를 실행한다. PyCUDA를 빌드하려면 CUDA 개발 도구가 필요하다.

```bash
python -c "import cv2, tensorrt, pycuda.driver, numpy"
python main.py --video sample.mp4 --show
python -m unittest -v test_falling
```

모의 테스트에는 NumPy와 OpenCV만 필요하다. 아래 C++ 설명은 별도 단일 클래스 모델용이다.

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
