# Raspberry Pi 5 물병 낙하 감지

Raspberry Pi OS 64비트와 CSI 카메라를 기준으로 한다. Pi에서 이 폴더를 ~/detect_falling에 복사했다고 가정한다. 아래 명령은 프로젝트 폴더에서 실행한다.

## 1. 카메라와 가상환경 준비

```bash
cd ~/detect_falling
[ ! -f falling/requirements.txt ] || cd falling
sudo apt update
sudo apt install -y python3-venv python3-picamera2 libgl1
rpicam-hello --list-cameras
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-cache-dir -r requirements.txt
python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda)'
python -c 'import cv2, ultralytics, ncnn, lap; from picamera2 import Picamera2; print(ultralytics.__version__)'
```

카메라가 목록에 있어야 실시간 입력이 가능하다. 시스템 Python으로 만든 가상환경에서 --system-site-packages 옵션을 써야 apt로 설치한 Picamera2와 libcamera를 읽을 수 있다. 다른 프로젝트의 가상환경은 복사하지 않는다.

### 설치 중 Errno 28이 발생하면

가상환경을 활성화한 상태에서 다음 명령으로 프로젝트, 가상환경, 임시 폴더의 여유 공간을 확인한다.

```bash
df -h . "$VIRTUAL_ENV" "$(python -c 'import tempfile; print(tempfile.gettempdir())')" /tmp
df -i . /tmp
python -m pip cache info
```

pip 다운로드 캐시를 비워도 된다면 `python -m pip cache purge`를 실행한다. 같은 사용자의 다른 프로젝트 캐시도 지워지며 설치한 패키지는 유지된다. 프로젝트 쪽에 공간이 충분하다면 아래처럼 임시 폴더를 지정해 다시 설치한다. Linux ARM64에서는 CPU 전용 PyTorch를 사용하며 torch.version.cuda는 None으로 표시된다.

```bash
mkdir -p .pip-tmp
TMPDIR="$PWD/.pip-tmp" python -m pip install --no-cache-dir -r requirements.txt
```

## 2. 모델 준비 (처음 한 번)

```bash
python -c 'from ultralytics import YOLO; YOLO("yolo26n.pt").export(format="ncnn", imgsz=416, embed=1, device="cpu")'
```

첫 다운로드에는 인터넷이 필요하다. embed=1로 추적에 쓸 특징 맵을 포함한다. 별도 ONNX 파일은 필요 없다. 이미 같은 설정으로 변환했다면 yolo26n_ncnn_model 폴더 전체를 main.py 옆에 두면 된다. 변환 문제를 분리하고 싶으면 python main.py --model yolo26n.pt --show 로 먼저 시험할 수 있다. 이 경우 PyTorch 모델이 로컬에 있어야 한다.

## 3. 실행과 선반 위치 조정

```bash
cd ~/detect_falling
[ ! -f falling/requirements.txt ] || cd falling
source .venv/bin/activate
python main.py --show --shelf 0.50
```

왼쪽 위에는 1부터 시작하는 처리 프레임 번호(Frame), 최근 최대 10프레임의 평균 처리 속도(FPS), 현재 프레임에 반환된 물병과 컵의 합계(Objects)가 표시된다.

카메라를 정면에 고정하고 선반 아래까지 보이게 한다. 화면의 하늘색 선을 물병 바닥에 맞춘다. 선반이 위에서 288픽셀 지점이고 영상 높이가 480픽셀이면 --shelf 0.60 으로 다시 실행한다. 물병 위에 READY가 뜨는지 확인한다. 미리보기는 q, 터미널은 Ctrl+C로 종료한다.

SSH 환경에서는 --show를 생략한다. 녹화 영상은 고정 프레임률 기준으로 분석한다.

```bash
python main.py --shelf 0.60
python main.py --video sample.mp4 --show --shelf 0.60
```

## 4. 결과 확인

터미널에 처리 FPS와 최근 추적 수가 나온다. 물병과 컵을 추적하고 물병 낙하 후보만 events.jsonl에 한 줄씩 추가한다. 첫 이벤트가 있어야 파일이 생긴다. elapsed_s는 입력 시작 후 경과 시간이고 processed_utc는 처리한 시각이다. 영상 자체는 저장하지 않는다.

- WAIT → READY. 검출 상자 하단이 선반선 ±화면 높이 5% 안에 있고 중심 높이가 0.5초간 기준에서 2.5% 이내로 유지되어야 한다.
- MOVING → FALL. 같은 ID의 중심이 두 구간 이상 연속으로 초당 화면 높이의 50% 이상 하강하고, 총 낙폭이 화면 높이의 12% 이상이며 중심이 선반선 아래에 있어야 한다. --speed 0.5와 --drop 0.12로 조정한다.
- 관측 간격이 0.35초를 넘거나 ID가 바뀌면 다시 대기한다. 빠르게 손으로 내리면 오탐이 생길 수 있고, 가림이나 낮은 FPS로 추적이 끊기면 놓칠 수 있다. 실환경에서 정지, 집어 들기, 낙하 영상을 비교해 조정한다.
- 처리 속도가 낮으면 모델을 imgsz=320으로 별도 폴더에서 다시 변환하고 실행 시 --model 경로 --imgsz 320을 사용한다.

## 5. 로직 테스트

```bash
python -m unittest -v
```

합성 좌표와 모의 검출 결과를 사용한다. 카메라와 실제 모델의 성능은 Pi에서 별도로 확인한다.

[Ultralytics Tracker](https://docs.ultralytics.com/modes/track/) · [Pi 배포 가이드](https://docs.ultralytics.com/guides/raspberry-pi/)
