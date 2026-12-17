"""카메라 노드와 게이트웨이가 함께 쓰는 약속입니다. 두 쪽이 같은 파일을 가져야 합니다.

- load_config()         : config.json (팀 이름, 브로커 주소, AI-G 주소)
- topic("cam1", "event"): 토픽 이름을 만듭니다  ->  team01/cam1/event
- connect(...)          : 브로커에 붙습니다 (paho-mqtt 1.x 와 2.x 어느 쪽이든)
- pack / unpack         : 파이썬 사전 <-> JSON 글자

토픽 규격 (팀/장치/종류)
    team/camN/status   상태. 5초마다. 유지(retain). 끊기면 브로커가 대신 {"online": false} 를 알림(유언)
    team/camN/event    사건. JSON. QoS 1 (적어도 한 번은 도착)
    team/camN/frame    화면. JPEG 그대로. QoS 0 (놓쳐도 됨)
    team/camN/cmd      명령. 대시보드 -> 노드
    team/all/cmd       모든 노드에게 보내는 명령
    team/gw/verify     게이트웨이가 낸 NPU 검증 결과
"""
import json
import time
from pathlib import Path

import paho.mqtt.client as mqtt

HERE = Path(__file__).resolve().parent


def load_config():
    path = HERE / "config.json"
    if not path.exists():
        raise SystemExit(f"config.json 이 없습니다: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


CONFIG = load_config()
TEAM = CONFIG["team"]


def topic(device, kind):
    return f"{TEAM}/{device}/{kind}"


def pack(data):
    return json.dumps(data, ensure_ascii=False)


def unpack(payload):
    try:
        return json.loads(payload.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None


def connect(name, on_message=None, subscribe=(), will=None, broker=None):
    """브로커에 붙어 클라이언트를 돌려줍니다. 끊기면 스스로 다시 붙고, 붙을 때마다 다시 구독합니다.

    name      : 이 장치의 이름 (브로커 안에서 겹치면 안 됨)
    subscribe : 구독할 토픽들
    will      : (토픽, 내용) 유언. 이 장치가 말없이 사라지면 브로커가 대신 발행합니다
    """
    client_id = f"{TEAM}-{name}"
    try:                                                   # paho-mqtt 2.x
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1, client_id=client_id)
    except AttributeError:                                 # paho-mqtt 1.x
        client = mqtt.Client(client_id=client_id)
    if will:
        client.will_set(will[0], will[1], qos=1, retain=True)

    def connected(c, userdata, flags, rc):
        print(f"[MQTT] 브로커에 연결됨 ({host})" if rc == 0 else f"[MQTT] 연결 거부, 코드 {rc}")
        for t in subscribe:
            c.subscribe(t, qos=1)

    def disconnected(c, userdata, rc):
        if rc != 0:
            print("[MQTT] 연결이 끊겼습니다. 다시 붙는 중...")

    client.on_connect = connected
    client.on_disconnect = disconnected
    if on_message:
        client.on_message = lambda c, u, m: on_message(m.topic, m.payload)
    client.reconnect_delay_set(min_delay=1, max_delay=5)
    host = broker or CONFIG["broker"]
    for attempt in range(1, 6):
        try:
            client.connect(host, 1883, keepalive=10)
            break
        except OSError as error:
            print(f"[MQTT] {host}:1883 에 붙지 못했습니다 ({error}). {attempt}/5")
            time.sleep(2)
    else:
        raise SystemExit("브로커에 붙지 못했습니다. config.json 의 broker 주소와, 브로커가 켜져 있는지 확인하세요.")
    client.loop_start()
    return client
