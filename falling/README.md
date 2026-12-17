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

## MQTT 카메라 노드

기존 `common.py`와 `config.json`의 브로커 및 팀 설정을 사용한다. 아래 명령은 앞의 가상환경과 라이브러리 경로를 설정한 뒤 실행한다. CSI는 `--source csi`, USB는 `--source 0`, 파일은 `--video sample.mp4`를 사용한다.

```bash
python cam_node.py --name cam1 --source 0 --show --max-age-ms 250
python -m unittest -v test_cam_node
```

### cam_node.py의 세 스레드

| 스레드 | 담당 |
| --- | --- |
| Camera (메인) | 캡처, ROI, 프레임 번호, 박스 캐시 갱신, 화면 합성, 미리보기 전달 |
| Inference | CUDA 컨텍스트와 모델 관리, 명령 적용, 전처리, TensorRT 비동기 추론, 후처리, 결과 전달 |
| MQTT | 연결, JPEG 인코딩, 영상 발행, 영역별 enter/leave 판정, 스냅샷과 상태 발행, 종료 처리 |

Paho의 네트워크 루프는 기존처럼 수신한 명령을 큐에 전달한다. 모델 변경은 CUDA 컨텍스트를 소유한 추론 스레드에서 실행한다.

### 카메라와 추론 사이의 더블 버퍼

첫 ROI 크기에 맞춰 일반 NumPy 메모리에 두 칸을 할당하고 재사용한다. 상태 변경과 프레임 번호 전달은 하나의 Condition으로 보호한다. 픽셀 복사 및 추론은 잠금 밖에서 수행한다.

```text
NOTHING → WRITING → READY → INFERRING → NOTHING
  빈 칸     입력 복사   대기     추론 및 결과 복사    반환
```

- 빈 칸만 쓸 수 있다. 두 칸 모두 사용 중이면 새 프레임은 추론에 넣지 않고 화면과 MQTT 미리보기 처리를 계속한다. READY 프레임은 도착 순서로 처리한다. 로컬 영상 파일은 모든 프레임의 처리를 기다린다.
- 카메라는 박스 잠금을 즉시 얻지 못하면 이전 캐시를 사용한다. 다른 프레임에서 나온 결과는 기본 250ms 이후 숨긴다. 표시용 박스는 상위 100개까지이며 이벤트는 전체 검출 결과를 사용한다.
- 영상의 FPS는 입력 처리 속도이고 Infer와 MQTT 상태의 fps는 추론 완료 속도다. 로그에서 ID는 추론 원본 번호, Age는 원본 수신 후 경과 시간, Camera Dropped는 빈 칸 부족으로 추론을 건너뛴 누적 프레임 수다. MQTT Dropped는 결과 큐에서 밀려난 누적 추론 결과 수다. 두 값은 터미널, 화면, MQTT 미리보기에 표시하며 미리보기 교체와 네트워크 전송 실패는 집계하지 않는다.

<<<<<<< HEAD
=======
### CUDA 비동기 추론

`cam_node.py`는 기본적으로 `.engine`을 전용 CUDA 스트림에서 `execute_async_v2()`로 실행한다. A의 완료 이벤트를 확인하는 동안 실시간 입력 B가 도착하면 추론 스레드가 B를 미리 전처리한다. 두 슬롯은 이때 모두 INFERRING 상태다. A의 완료를 확인하고 출력 복사와 후처리를 끝낸 뒤 B를 GPU에 보낸다. MQTT로 모델이 바뀌면 B의 원본을 새 모델에 맞게 다시 전처리한다.

호스트 메모리는 일반 NumPy 배열이며 양방향 CUDA 복사는 동기식이다. 로컬 영상은 프레임별 결과를 기다리므로 선행 전처리를 생략한다. `.pt`와 단독 `main.py` 실행 방식은 그대로다.

같은 실시간 입력에서 기존 명령에 `--sync`를 붙여 동기 모드와 비교한다. 화면의 Infer, 로그의 Age와 Dropped를 함께 확인한다. MQTT의 infer_ms에는 해당 프레임의 선행 전처리 시간과 추론 제출부터 후처리까지 걸린 시간이 포함된다.

>>>>>>> 5595c28f11c0a8f5c0602d81d164925a9cb5ddb5
### MQTT 전송과 종료

실시간 미리보기는 최신 한 장을 대기시키고 QoS 0으로 발행한다. 추론 결과는 최대 4건의 FIFO에 순서대로 전달한다. 큐가 가득 차면 가장 오래된 결과를 버리고 새 결과를 넣는다. 버린 결과는 이벤트 판단에 반영되지 않아 과부하 시 enter/leave 시점이나 발생 여부가 달라질 수 있다. 검출이 있으면 박스를 그리기 전의 ROI를 복사해 원본 버퍼를 덮어쓴 뒤에도 이벤트 사진을 보존한다. 이 복사본과 미리보기는 추론용 두 칸과 별도로 보관한다.

이벤트는 QoS 1, 상태는 QoS 1과 retain을 사용한다. 정상 종료 시 대기 중인 결과를 처리한 후 offline 상태를 발행한다. 추론 FPS와 MQTT 발행률은 다를 수 있다.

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
