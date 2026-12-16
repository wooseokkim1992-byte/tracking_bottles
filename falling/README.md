# Raspberry Pi 5 플라스틱 컵 검출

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
python -c 'import cv2, ultralytics, yaml; from picamera2 import Picamera2; print(ultralytics.__version__)'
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

## 2. 모델과 클래스

Git에서 제외한 best.pt는 main.py 옆에 별도로 복사한다. data.yaml의 names에 있는 이름과 컵 계열 이름을 모델 클래스 이름과 대조해 일치하는 ID만 검출한다. 학습 데이터의 Windows 경로는 사용하지 않는다.

현재 best.pt는 0번 plastic cup 한 종류만 학습했다. 다른 모델을 지정하면 cup, paper cup, coffee mug, tumbler 등도 해당 모델이 지원하는 범위에서 선택된다. COCO 모델의 person, bottle, bowl, wine glass는 기본 설정에서 제외된다.

## 3. 실행

```bash
python main.py --show
python main.py --show --conf 0.25 --imgsz 416
python main.py --video sample.mp4 --show
```

기본 입력 크기는 640, 신뢰도 하한은 0.25이다. 화면에 클래스 이름, 신뢰도, 바운딩 박스, 프레임 번호, 최근 최대 10프레임의 처리 FPS, 현재 검출 개수가 표시된다. SSH에서는 --show를 생략한다. q 또는 Ctrl+C로 종료한다.

## 4. 테스트

```bash
python -m unittest -v
```
