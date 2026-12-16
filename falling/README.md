# Jetson Nano에서 YOLOv8n으로 플라스틱 컵 검출하기

대상은 **Jetson Nano 2GB/4GB, JetPack 4.6.1~4.6.6, TensorRT 8.2**다. 시스템 Python 3.6과 PyCUDA로 TensorRT 엔진을 실행한다. Jetson Orin Nano의 TensorRT 10 이상에서는 이 코드의 바인딩 API를 사용할 수 없다.

기존 `best.pt`는 단일 클래스 `plastic cup`(0)을 학습한 YOLOv8n이다. 이 프로그램은 검출만 수행한다. 화면에서 프레임 번호, 처리 FPS, 현재 컵 개수, 위치와 신뢰도를 확인할 수 있다.

## 1. Jetson에서 환경 확인

아래 명령은 `main.py`가 있는 폴더에서 실행한다. 기존 Raspberry Pi용 `requirements.txt`와 가상환경은 사용하지 않는다. JetPack에 포함된 CUDA, TensorRT 및 OpenCV를 우선 사용한다.

```bash
cat /proc/device-tree/model; echo
head -1 /etc/nv_tegra_release
dpkg -l | grep -E 'nvinfer|nvonnxparser'
ls /usr/src/tensorrt/bin/trtexec
/usr/bin/python3 - <<'PY'
import cv2, numpy, tensorrt as trt
import pycuda.driver as cuda
cuda.init()
print("GPU", cuda.Device(0).name())
print("TensorRT", trt.__version__, "OpenCV", cv2.__version__, "NumPy", numpy.__version__)
print("NMS", hasattr(cv2.dnn, "NMSBoxes"))
PY
```

누락된 패키지만 설치하고 위 명령을 다시 실행한다.

```bash
sudo apt update
sudo apt install python3-numpy python3-opencv python3-libnvinfer python3-pycuda
```

저장소에서 패키지를 찾지 못하면 `apt-cache policy python3-pycuda python3-libnvinfer`로 확인한다. JetPack 이미지에 맞는 NVIDIA 저장소와 Ubuntu 저장소 구성이 필요하다. `trtexec`가 없으면 같은 JetPack의 TensorRT 개발 도구를 설치한다. OpenCV는 `cv2.dnn.NMSBoxes`를 제공해야 한다. 가상환경이 필요하면 `/usr/bin/python3 -m venv --system-site-packages .venv`로 생성한다.

## 2. Jetson에서 FP16 엔진 만들기

배포 ZIP에 있는 `cup_v8n_320.onnx`와 `cup_v8n_640.onnx`를 main.py 옆에 둔다. Git으로 코드만 받은 경우 아래 5절에서 모델을 준비한다. 320 모델로 시작하려면 첫 번째 명령만 실행한다.

```bash
/usr/src/tensorrt/bin/trtexec --onnx=cup_v8n_320.onnx --saveEngine=cup_v8n_320_fp16.engine --workspace=512 --fp16
/usr/src/tensorrt/bin/trtexec --onnx=cup_v8n_640.onnx --saveEngine=cup_v8n_640_fp16.engine --workspace=512 --fp16
```

`--fp16`은 지원되는 레이어에서 FP16 연산을 허용한다. 엔진은 실제 추론할 보드에서 빌드하고 JetPack이나 TensorRT 버전이 바뀌면 다시 만든다. 신뢰하는 출처의 모델과 엔진만 사용한다. 성능을 비교하려면 같은 ONNX에서 `--fp16`을 빼고 다른 이름으로 FP32 엔진을 생성한다.

| 모델 | 입력 NCHW | 출력 | 용도 |
|---|---|---|---|
| cup_v8n_320_fp16.engine | 1×3×320×320 | 1×5×2100 | 기본 실행 |
| cup_v8n_640_fp16.engine | 1×3×640×640 | 1×5×8400 | 작은 컵과 경계선 검출 비교 |

`main.py`는 trtexec가 만든 정적 엔진에서 크기와 자료형을 읽는다. `--imgsz` 대신 `--engine`으로 해상도를 선택한다. 출력 5채널은 중심 x, 중심 y, 너비, 높이, 컵 점수다. 별도 objectness를 곱하지 않는다. COCO용 84채널, NMS가 내장된 출력, 동적 입력, Ultralytics 메타데이터가 붙은 엔진은 이 실행기의 대상이 아니다.

## 3. 실행

먼저 직접 촬영한 영상 파일로 검증한다. `sample.mp4`는 실제 경로로 바꾼다.

```bash
/usr/bin/python3 main.py --video sample.mp4 --show
/usr/bin/python3 main.py --engine cup_v8n_640_fp16.engine --video sample.mp4 --show
```

USB 웹캠은 기본 장치 0을 사용한다. 화면이 없는 SSH 세션에서는 `--show`를 생략한다.

```bash
/usr/bin/python3 main.py --source 0 --show
/usr/bin/python3 main.py --source 0 --conf 0.25 --iou 0.45 --roi 80 60 480 360 --show
```

- `--roi X Y W H`는 원본 픽셀 기준으로 지정한 영역만 잘라 검출하고 표시한다. 영역 밖의 컵은 감지할 수 없다.
- `--conf`는 검출 점수 하한, `--iou`는 중복 상자를 제거하는 NMS 기준이다.
- `--video`는 `--source`의 별칭이고 `--model`은 `--engine`과 같다.
- q 또는 Ctrl+C로 종료한다. 종료 시 검출 프레임 비율과 검출된 프레임별 최고 점수의 평균이 출력된다. 미검출은 평균에서 빠지고 오검출은 포함된다. 같은 영상의 컵 위치와 비교해 누락과 오검출을 따로 확인한다.

### CSI 카메라

기존 IMX708 모듈은 보드와 JetPack에 맞는 드라이버가 필요하다. [RidgeRun의 공개 Nano 패치](https://github.com/RidgeRun/NVIDIA-Jetson-IMX708-RPIV3)는 JetPack 4.6.4용이다. 먼저 카메라가 Argus에서 작동하는지 확인한다. OpenCV 빌드 정보에서 GStreamer가 YES여야 한다.

```bash
/usr/bin/python3 -c 'import cv2; print(cv2.getBuildInformation())' | grep GStreamer
gst-inspect-1.0 nvarguscamerasrc
/usr/bin/python3 main.py --show --source 'nvarguscamerasrc sensor-id=0 ! nvvidconv ! video/x-raw,width=640,height=480,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false'
```

## 4. 오류 확인 및 성능 측정

- 엔진 로딩이 실패하면 모델 경로, TensorRT 버전, 엔진을 만든 보드를 먼저 확인한다. ONNX를 직접 `--engine`에 넘길 수 없다.
- 빌드 중 메모리가 부족하면 320 모델부터 실행하고 다른 GPU 프로그램을 종료한다. 파서 오류가 나면 `--verbose`를 추가해 첫 실패 레이어를 확인한다.
- 카메라가 열리지 않으면 `ls /dev/video*`로 장치 번호를 확인하고 먼저 영상 파일로 실행해 카메라 문제와 구분한다.
- 표시 FPS는 최근 최대 10프레임의 처리 속도다. 엔진만 측정할 때는 아래 명령을 쓰고, 별도 터미널에서 `tegrastats`로 GPU 및 메모리 사용을 확인한다.

```bash
/usr/src/tensorrt/bin/trtexec --loadEngine=cup_v8n_320_fp16.engine --duration=30
```

## 5. ONNX가 없는 경우에만 Mac 또는 학습 PC에서 변환

`best.pt`가 있는 폴더에서 기존 학습용 Python 환경으로 실행한다. 변환된 두 ONNX만 Jetson으로 옮긴다. 학습 데이터와 `data.yaml`은 Jetson 추론에 필요하지 않다.

```bash
python -m pip install 'ultralytics==8.4.240' 'onnx>=1.17,<2'
python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copy2
from ultralytics import YOLO
import onnx

for size in (320, 640):
    with TemporaryDirectory() as tmp:
        model = YOLO(copy2('best.pt', tmp))
        assert model.names == {0: 'plastic cup'}, model.names
        output = model.export(format='onnx', imgsz=size, batch=1, opset=12,
                              dynamic=False, simplify=False, device='cpu')
        onnx.checker.check_model(str(output))
        copy2(output, Path('cup_v8n_{}.onnx'.format(size)))
PY
```

참고 자료는 [JetPack 4.6.6](https://developer.nvidia.com/jetpack-sdk-466)과 [TensorRT 8.2 trtexec](https://github.com/NVIDIA/TensorRT/tree/release/8.2/samples/trtexec)에서 확인할 수 있다.

## 6. 로컬 테스트

배포 ZIP에 포함된 `test_nano.py`는 OpenCV와 NumPy만으로 실행된다. `python3 -m unittest -v test_nano`로 전처리, 좌표 복원, NMS, ROI, 통계, 모의 TensorRT 실행을 검사한다. 저장소의 기존 `test_falling.py`는 이전 Raspberry Pi용 API를 대상으로 한다. 실제 TensorRT 엔진 빌드와 GPU 추론은 Jetson에서 2~3절로 확인한다.
