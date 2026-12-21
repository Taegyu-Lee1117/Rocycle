# ROCycle

컨베이어 위를 지나가는 재활용품을 고정 카메라로 인식하고, 두산 협동로봇이 움직이는 물체를 그대로 집어 품목별 통에 분류하는 ROS 2 기반 분류 시스템

<!-- 시연 영상: 유튜브 업로드 후 VIDEO_ID 두 곳을 실제 영상 ID로 바꾸고 이 주석을 풀면 됩니다.
## 시연 영상

<div align="center">

[![ROCycle 시연 영상](https://img.youtube.com/vi/VIDEO_ID/hqdefault.jpg)](https://www.youtube.com/watch?v=VIDEO_ID)

</div>
-->

## 프로젝트 개요

- **목표**: 벨트 위에서 계속 움직이는 물체를 인식 · 추적 · 예측해서 집고, 카메라로 볼 수 없는 것(캔 속 내용물)은 로봇 힘 센서로 확인하며, 판단이 어려운 물체는 사람에게 넘기는 현장형 분류 자동화 구현
- **주요 기능**: 이동 물체 예측 파지, 무게 확인, 순응 제어 사람 인계, 배치 확인, 처리 기록 · 관제 화면
- **팀 구성**: 4명
- **사용 장비**: Doosan M0609, OnRobot RG2, Logitech C270(고정 카메라), Intel RealSense(손목 카메라), 스테퍼 모터 컨베이어
- **개발 환경**: Ubuntu 24.04, ROS 2 Jazzy, Python 3.12, CycloneDDS, Docker + NVIDIA GPU
- **주요 기술 스택**: ROS 2, Doosan ROS 2 서비스, OpenCV, 칼만 필터, YOLO12s(Ultralytics), FastAPI, PostgreSQL

<div align="center">
<img src="handover/setup_photos/robot_belt_bins_example1.jpg" alt="벨트 위 캔을 RG2로 파지하는 M0609과 분류통" width="640">
</div>

## 담당 역할

카메라가 본 물체를 **로봇이 정확히 집고, 안전하게 처리하고, 기록으로 남기기까지**의 로봇 제어 전 과정을 담당했습니다. 고정 카메라 픽셀을 로봇 좌표로 바꾸고, 칼만 필터로 물체의 미래 위치를 예측해 이동 중 파지한 뒤, 무게 확인 · 사람 인계 · 배치 확인으로 이어지는 제어 흐름을 구성했습니다.

<div align="center">
<img src="docs/readme/role_pipeline.png" alt="좌표 변환부터 배치 확인까지의 로봇 제어 파이프라인" width="900">
</div>

- **좌표 캘리브레이션** — C270 내부 파라미터, Eye-to-Hand 변환, 5점 티칭 벨트 평면과 광선 교차, 실측 5점 유사변환 보정으로 픽셀을 로봇 베이스 좌표로 변환합니다. 좌표 오차 RMS 4.5mm, 최대 8.6mm.
- **칼만 추적 · 예측 파지** — 벨트 방향(X) 등속 칼만 필터로 위치 · 속도를 추정하고, 이동 + 하강 + 그리퍼 닫힘 시간만큼 뒤의 위치로 가서 움직이는 물체를 집습니다. 예측에 쓰는 속도는 실측 벨트 속도 범위(4.6~5.3mm/s)로 제한합니다.
- **무게 확인** — 파지 전후 `get_workpiece_weight` 차이를 항상 같은 측정 자세에서 계산하고, 분류 결과와 상관없이 200g을 넘으면 확인 필요 통으로 보냅니다.
- **순응 제어 사람 인계** — 라벨 페트병을 들어 올린 뒤 `task_compliance_ctrl`로 저강성 상태를 만들고, 수평 당김 속도로 사람이 받는 순간을 감지해 그리퍼를 엽니다.
- **파지 · 배치 확인과 안전** — 그리퍼 관절값으로 파지 성공과 통 배치를 판정하고, 도달 한계 전 벨트 자동 정지, 구조물별 z 하한 규칙으로 위험한 목표를 실행 전에 거부합니다.
- **인식 · 통신 · 기록** — YOLO12s 학습 · 평가와 Docker GPU 추론, CycloneDDS 멀티 PC 통신, 처리 결과를 DB로 보내는 브리지 노드와 FastAPI · 관제 화면을 연결했습니다.

관련 구현은 제어 노드와 좌표 · 예측 모듈, 설정 파일에서 확인할 수 있습니다. [tracking_pick_node.py](rocycle_robot/tracking_pick_node.py), [geometry/](rocycle_robot/geometry/), [db_bridge_node.py](rocycle_robot/db_bridge_node.py), [config/](config/)

## 시스템 구성

### 문제 정의

- 정지한 물체를 집는 pick & place와 달리, 컨베이어 위 물체는 인식부터 로봇 도착까지 계속 움직이므로 검출 좌표를 그대로 쓰면 빈 곳을 집게 됩니다.
- 깊이 정보가 없는 고정 RGB 카메라 한 대로는 픽셀만으로 3차원 위치를 알 수 없습니다.
- 캔 속 내용물처럼 카메라로 볼 수 없는 정보가 있고, 분류 신뢰도만으로는 오분류를 걸러낼 수 없습니다. (정답 0.63~0.92, 오분류 0.51~0.91로 겹침)
- 사람에게 물체를 건넬 때는 로봇이 사람의 동작을 알아차려야 하고, 잘못 판단하면 물체를 떨어뜨립니다.

### 해결 방안

- 물체가 항상 벨트 위에 있다는 조건을 이용해 픽셀 광선과 벨트 평면의 교점으로 로봇 좌표를 구합니다.
- 칼만 필터로 추정한 속도로 로봇이 닿는 순간의 위치를 예측해 이동 중 파지합니다.
- 비전으로 못 보는 내용물은 로봇 힘 센서로 무게를 재서 확인하고, **분류 결과를 안전 판단에 쓰지 않습니다.**
- 판단이 어려운 물체는 억지로 처리하지 않고 확인 필요 통으로 보내며, 미학습 물체는 손대지 않습니다.
- 처리 결과는 읽기 전용 DB 브리지를 거쳐 PostgreSQL과 관제 화면에 기록합니다.

<div align="center">

### 시스템 아키텍처

<img src="docs/readme/system_architecture.png" alt="시스템 아키텍처" width="900">

### 처리 흐름도

<img src="docs/readme/process_flow.png" alt="물체 하나의 처리 흐름" width="420">

</div>

| 구성 요소 | 역할 |
| --- | --- |
| `recycle_detection` (Docker GPU) | C270 영상으로 YOLO12s 추론, 클래스 · 신뢰도 · 중심 픽셀 · bbox 발행 |
| `tracking_pick_node` | 좌표 변환, 칼만 추적 · 예측, 파지 · 무게 · 인계 · 배치 확인, 처리 상태머신 |
| `conveyor_node` | 스테퍼 컨베이어 START / STOP |
| Doosan ROS 2 Driver | M0609 모션, 힘 센서, 순응 제어 서비스 |
| `db_bridge_node` | `/ui/state`에서 처리 완료 결과만 추출해 API로 전송 (로봇에 명령하지 않음) |
| FastAPI · PostgreSQL · Web UI | 처리 기록, 대시보드, 확인 필요 목록 검토, 일 / 주 / 월 통계 |

### 분류 규칙

| 인식 품목 | 처리 |
| --- | --- |
| `can` 캔 | 무게 확인 → 200g 이하 캔 통, 초과 시 확인 필요 통 |
| `pet_labeled` 라벨 페트병 | 무게 확인 → 사람에게 인계, 15초 안에 안 받으면 확인 필요 통 |
| `plastic` 뚜껑 · 용기 | 플라스틱 통 |
| `battery` 건전지 | 건전지 통 |
| `plastic_bag` 비닐 | 재질 판별이 어려워 확인 필요 통 |
| 인식되지 않은 물체 | 파지하지 않고 벨트 끝으로 통과 |

## 핵심 기술 상세

### 1. 픽셀 → 로봇 베이스 좌표 변환

<div align="center">
<img src="docs/readme/calibration.png" alt="카메라 한 대로 로봇 좌표를 얻는 4단계" width="900">
</div>

좌표가 틀리면 로봇은 겉보기에 정상 동작하면서 mm 단위로 계속 어긋납니다. 깊이 없는 3D 계산, 임의 값 단위테스트(실측 157mm 오차), 이론 보정만 적용한 방식을 거쳐, 벨트 평면 가정과 실측 기반 경험적 보정으로 정리했습니다. 실패한 변환 파일은 지우지 않고 `_suspect`를 붙여 [`calib_capture/`](calib_capture/)에 남겨 두었습니다.

### 2. 칼만 필터 추적과 예측 파지

<div align="center">
<img src="docs/readme/predictive_grasp.png" alt="예측 시간 구성과 예측 속도 제한" width="900">
</div>

약 1초 관측한 속도로 7~11초 뒤 위치를 외삽하는 구조라, 칼만 속도 추정이 조금만 흔들려도 허공을 집었습니다. 벨트가 정속이라는 실측 근거로 **예측에 쓰는 속도만** 4.6~5.3mm/s로 제한하고 필터 상태는 그대로 두어, 추적 · 매칭 성능은 유지하면서 파지 위치를 안정시켰습니다. 물체가 도달 한계(x 590mm)에 가까워지면 벨트를 자동으로 멈추고, 이미 넘어간 물체는 현재 위치로 판정해 바로 포기합니다.

### 3. 힘 센서 무게 확인

같은 빈 캔이 -42g ~ +168g으로 흔들려, 노이즈 → 벨트 진동 → **측정 두 시점의 로봇 자세 차이** 순으로 원인을 좁혔습니다. 파지 전은 복귀 위치, 파지 후는 파지점에서 재서 중력 보상 오차가 무게에 섞였던 것입니다.

| 항목 | 개선 전 | 개선 후 |
| --- | --- | --- |
| 측정 자세 | 파지 전 · 후 자세가 다름 | 파지 후 **항상 같은 측정 자세**로 이동 |
| 벨트 | 가동 중 계량 | 계량하는 동안 **잠깐 정지** |
| 빈 캔 측정 분산 | 211.4g | **46.8g** |
| 판정 방식 | 정밀 계량 | 로드셀 진동(약 ±45g)을 고려해 **"비었나 / 확실히 무겁나"** 판별 |
| 오분류 대응 | 캔만 무게 검사 | 캔 · 라벨 페트병 **모두 같은 200g 기준** → 어느 쪽으로 오분류돼도 결과 동일 |

### 4. 순응 제어 사람 인계

<div align="center">
<img src="docs/readme/compliance_handoff.png" alt="순응 제어 인계 순서와 처짐 · 당김 속도 구분" width="900">
</div>

처음에는 누적 변위만으로 당김을 판정해, 사람이 손대지 않아도 중력 처짐이 쌓여 그리퍼가 열렸습니다. 처짐은 느리고 아래 방향, 당김은 빠르고 수평이라는 차이를 이용해 **수평 속도 조건**을 추가했고, 추정값(15mm/s) 대신 실측한 당김 속도를 바탕으로 기준을 3.0mm/s로 잡았습니다.

### 5. 파지 · 배치 확인

| 항목 | 개선 전 | 개선 후 |
| --- | --- | --- |
| 배치 확인 신호 | 손목 카메라 배경 비율 (실패 사례 4건 중 1건만 정답) | **그리퍼 관절값** 경계 -0.06rad |
| 경계 근거 | 4건 | 11건 (배치 성공 -0.4793 ~ -0.2856rad, 파지 실패 +0.1622rad) |
| 결과 | 표본이 늘자 불일치 | 과거 11건 재판정 **11/11**, 최종 시연 오탐 0건 |

파지 직후에도 품목별 관절값 기준으로 파지 실패를 감지해, 실패하면 배치 · 계량을 생략하고 다음 대상으로 넘어갑니다. 손목 카메라(RealSense)는 판정에서 빼고 파지 · 배치 장면 기록용으로만 사용합니다.

### 6. 인식 모델과 GPU 추론

- **YOLO12s v6**: `battery` `can` `paper` `pet_labeled` `plastic` `plastic_bag` 6클래스. v5에서 라벨 없는 페트병이 `pet_labeled`로 신뢰도 0.94의 오분류를 반복해 `pet_unlabeled`를 빼고 `plastic`을 새로 학습했습니다. 학습 설정 · 지표는 [`models/v6/`](models/v6/)에 있습니다.
- **Docker GPU 분리**: 카메라와 제어 노드는 Host, YOLO는 GPU 컨테이너에서 실행하고 토픽으로 연결했습니다.

| 항목 | CPU 추론 | GPU 추론 |
| --- | --- | --- |
| 검출 중 전체 CPU 사용률 | 약 45.6% | 약 11.6% |
| 검출 노드 | 약 7코어 | 약 0.3코어 |
| 검출 발행률 | - | 7.49Hz (카메라 7.5Hz 상한) |

### 통합 결과

7종 물체를 이어서 흘리는 전체 시나리오를 3회(CPU 추론 2회, GPU 추론 1회) 실행해 **파지 실패 0건, 도달 한계 이탈 0건, 배치 확인 오탐 0건**을 확인했습니다. 사이클 시간은 물체당 17~24초입니다.

## 트러블슈팅

| 문제 | Before | After |
| --- | --- | --- |
| ⭐ 1. 같은 빈 캔의 무게가 크게 흔들림 | net 값 폭 211.4g | 46.8g (3표본) |
| 2. 계산 좌표가 실제 위치와 어긋남 | 실물 오차 157mm | RMS 4.5mm |
| 3. 칼만 속도가 튀어 허공을 집음 | 34.12mm/s 오추정 | 예측 속도 4.6~5.3mm/s로 제한 |
| 4. 사람이 안 받았는데 그리퍼가 열림 | 2.9초 만에 오탐 개방 | 인계 7회 · 오탐 0회 |
| 5. 배치 확인 지표가 표본이 늘자 틀림 | 4건 중 1건 정답 | 11건 일치 |
| 6. 라벨 없는 페트병을 라벨 있는 병으로 확신 | 신뢰도 0.94 오분류 | 클래스 정리 후 오분류 경로 제거 |

### ⭐ 1. 같은 빈 캔의 무게가 -42g ~ +168g으로 흔들리던 문제

- 🔍 **상황** 카메라로 캔 속 내용물을 볼 수 없어서, 파지 전후 힘 센서 값 차이(net)로 무게를 재 내용물이 든 캔을 걸러냈습니다.
- 🔴 **문제** 약 16g인 같은 빈 캔이 -42g ~ +168g으로 나와, 빈 캔이 확인 필요 통으로 잘못 갔습니다.
- 🟡 **원인** 센서 노이즈(정지 상태 ±38g)와 벨트 진동을 차례로 확인해 제외했습니다. 실제 원인은 **두 측정 시점의 로봇 자세 차이**였습니다. 파지 전은 복귀 위치, 파지 후는 파지점에서 재서 중력 보상 오차가 무게에 섞였습니다.
- 🔵 **수정** 파지 후 항상 **같은 측정 자세**로 이동해 재고, 계량하는 1~2초 동안 벨트를 잠깐 세웠습니다. 로드셀 자체 진동(약 ±45g)이 남아 정밀 계량 대신 "비었나 / 확실히 무겁나"를 200g 기준으로 판별하도록 바꿨습니다.
- 🟢 **결과** 같은 빈 캔의 net 값 폭 **211.4g → 46.8g** (자세 통일 후 3표본). 시나리오 3회에서 빈 캔은 모두 캔 통으로 갔습니다.
- 🔗 [tracking_pick_node.py](rocycle_robot/tracking_pick_node.py)

### 2. 계산된 좌표가 실제 물체 위치와 어긋나던 문제

- 🔴 **문제** 카메라 픽셀을 로봇 좌표로 바꾼 값이 실제 물체 위치와 어긋났고, 세 번 고쳐도 오차가 남았습니다.
- 🟡 **원인** 매번 다른 원인이었습니다. 깊이 없는 카메라 한 대로 3차원 좌표를 구하려 했고, 임의 값으로 통과한 단위테스트는 실물에서 157mm 오차를 냈고, 이론 보정만으로는 일정한 방향의 오차가 남았습니다.
- 🔵 **수정** 물체는 항상 벨트 위에 있다는 점을 이용해 **벨트 평면과 픽셀 광선의 교점**으로 좌표를 구하고(5점 티칭), 실측 5점으로 평면 안 보정을 더했습니다. 실패한 변환 파일은 지우지 않고 `_suspect`를 붙여 남겼습니다.
- 🟢 **결과** 좌표 오차 **RMS 4.5mm**, 최대 8.6mm. 그리퍼 개폐폭 110mm 대비 충분한 여유로 파지 실패 0건.
- 🔗 [plane_intersection.py](rocycle_robot/geometry/plane_intersection.py) · [belt_correction.py](rocycle_robot/geometry/belt_correction.py)

### 3. 칼만 속도 추정이 튀어서 허공을 집던 문제

- 🔴 **문제** 로봇이 물체보다 앞쪽 허공을 집거나, 도달 한계를 넘은 위치로 가려 했습니다.
- 🟡 **원인** 약 1초 관측한 속도로 7~11초 뒤를 예측하는 구조라, 속도가 조금만 틀려도 위치가 크게 어긋났습니다. 실제 약 3mm/s 구간을 34.12mm/s로 추정한 경우도 있었습니다.
- 🔵 **수정** 벨트는 정속이고 역주행하지 않으므로, **예측에 쓰는 속도만** 실측 범위(4.6~5.3mm/s)로 제한했습니다. 필터 상태는 그대로 두어 추적 · 매칭 성능은 유지했습니다.
- 🟢 **결과** 12초 외삽에서도 오차 8mm 이내, 최종 시나리오 파지 실패 0건.
- 🔗 [kalman_1d.py](rocycle_robot/geometry/kalman_1d.py)

### 4. 사람이 받지 않았는데 그리퍼가 열려 물체가 떨어지던 문제

- 🔴 **문제** 순응 제어로 사람에게 페트병을 건넬 때, 아무도 손대지 않았는데 약 3초 만에 그리퍼가 열렸습니다.
- 🟡 **원인** 누적 변위만으로 당김을 판정해, 중력으로 천천히 처지는 움직임도 시간이 지나면 기준을 넘었습니다.
- 🔵 **수정** "당김은 빠르고 수평, 처짐은 느리고 아래"라는 차이를 이용해 **수평 속도 조건**(2회 연속)을 추가했습니다. 처음 추정한 기준(15mm/s)으로는 실제 당김을 놓쳐, 당김과 처짐을 직접 재서 **3.0mm/s**로 다시 정했습니다.
- 🟢 **결과** 인계 성공 7회, 오탐 개방 0회.
- 🔗 [tracking_pick_node.py](rocycle_robot/tracking_pick_node.py)

### 5. 배치 확인 지표가 표본이 늘자 맞지 않던 문제

- 🔴 **문제** 손목 카메라에서 배경이 보이는 비율로 배치 성공을 판정했는데, 실패 사례가 나오자 4건 중 1건만 맞았습니다.
- 🟡 **원인** 파지에 실패하면 물체가 그리퍼 바로 아래 벨트에 남아, 카메라로는 "물린 물체"와 "아래에 놓인 물체"가 거의 같게 보였습니다.
- 🔵 **수정** 카메라 지표는 판정에서 빼고 기록용으로만 쓰고, **그리퍼 관절값**으로 판정 방식을 바꿔 11건으로 경계(-0.06rad)를 다시 정했습니다.
- 🟢 **결과** 기존 기록 11건 모두 일치, 최종 시연 배치 확인 오탐 0건.

### 6. 라벨 없는 페트병을 라벨 있는 페트병으로 확신하던 문제

- 🔴 **문제** 라벨 있는 병은 사람에게, 없는 병은 플라스틱 통으로 보내는데, 라벨 없는 병이 신뢰도 0.94로 잘못 인식돼 임계값으로도 걸러낼 수 없었습니다.
- 🟡 **원인** 투명한 무라벨 병은 RGB 카메라 한 대로 형태 정보가 부족했고, 데이터를 다시 모을 시간이 없었습니다.
- 🔵 **수정** 구분이 안 되는 클래스를 억지로 유지하지 않고 v6에서 `pet_unlabeled`를 빼고, 많이 들어오는 뚜껑 · 용기류를 `plastic`으로 새로 학습했습니다.
- 🟢 **결과** 라벨 없는 병을 사람에게 내미는 잘못된 경로가 사라졌습니다. 라벨 없는 병의 재활용 분리는 깊이 카메라 등으로 구분할 수 있을 때의 과제로 남겼습니다.
- 🔗 [models/v6/](models/v6/) · [item_routing.yaml](config/item_routing.yaml)

## ROS 2 인터페이스 · 설정

| 종류 | 이름 | 역할 |
| --- | --- | --- |
| Topic | `/image_raw` | C270 원본 영상 |
| Topic | `/recycle_detection/detections` | 클래스, 신뢰도, 중심 픽셀, bbox |
| Topic | `/tracking/base_detection` | 로봇 베이스 좌표 (확인용) |
| Topic | `/conveyor_command` | 컨베이어 START / STOP |
| Topic | `/voice_command`, `/voice/tts/say` | 음성 명령 · 안내 |
| Topic | `/ui/state`, `/ui/alert`, `/ui/detections` | 상태 · 단계 · 마지막 처리 결과, 알림, 화면용 검출 |
| Topic | `/onrobot_joint_states` | 그리퍼 관절값 (파지 · 배치 확인) |
| Service | `/dsr01/dsr_controller2/motion/move_line` | 직선 이동 |
| Service | `/dsr01/dsr_controller2/aux_control/get_current_posx` | 현재 TCP 위치 (인계 당김 감지) |
| Service | `/dsr01/dsr_controller2/force/get_workpiece_weight` | 무게 측정 |
| Service | `/dsr01/dsr_controller2/force/task_compliance_ctrl` | 순응 제어 진입 |
| Service | `/dsr01/dsr_controller2/force/release_compliance_ctrl` | 순응 제어 해제 |
| Service | `/onrobot/sendCommand` | RG2 개폐 · 파지력 |

| 설정 파일 | 내용 |
| --- | --- |
| [`config/tracking.yaml`](config/tracking.yaml) | 카메라 내부 파라미터, 벨트 평면, 칼만 예측 속도 범위 |
| [`config/motion_timing.yaml`](config/motion_timing.yaml) | 실측 이동 · 하강 시간, 대기 자세, 도달 한계 |
| [`config/gripper_profiles.yaml`](config/gripper_profiles.yaml) | 품목별 파지력, 닫힘 대기, 하강 깊이, 파지 실패 관절값 |
| [`config/item_routing.yaml`](config/item_routing.yaml) | 품목별 처리 경로, 무게 기준, 사람 인계 파라미터 |
| [`config/obstacles.yaml`](config/obstacles.yaml) | 구조물별 z 하한 규칙 |
| [`config/bin_teach_points.py`](config/bin_teach_points.py) | 분류통 티칭 좌표 |

- ROS Domain ID: `30`, RMW: `rmw_cyclonedds_cpp`
- 모든 로봇 목표 좌표는 로봇 베이스 좌표계(DR_BASE) 기준

> 실제 로봇 실행 전 캘리브레이션 파일, 통 티칭 좌표, 비상정지 장치와 주변 안전 상태를 반드시 확인해야 합니다.

## 실행 방법

### 공통 환경 (모든 PC)

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=30
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$HOME/.config/cyclonedds/cyclonedds.xml
```

`cyclonedds.xml`의 `NetworkInterface`에는 `lo`가 아니라 그 PC의 실제 인터페이스를, `Peers`에는 자기 자신을 뺀 나머지 PC IP를 넣습니다.

### 빌드

```bash
cd ~/ros2_ws/src && git clone https://github.com/Taegyu-Lee1117/Rocycle.git rocycle_robot
cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash
```

> `pip install ultralytics`가 numpy를 2.x로 올리면 `cv_bridge`가 깨집니다. 시스템 `python3-opencv`와 `numpy<2`를 사용합니다.

### 관제 PC (로봇 · 비전)

```bash
# 1. 로봇 스택
ros2 launch m0609_rg2_bringup bringup.launch.py mode:=real host:=<로봇 IP> rt_host:=<RT IP> camera:=false

# 2. 고정 카메라 (재부팅마다 번호가 바뀌므로 by-id 경로 사용)
ros2 run v4l2_camera v4l2_camera_node --ros-args \
  -p video_device:="/dev/v4l/by-id/usb-046d_C270_HD_WEBCAM_<ID>-video-index0" \
  -p image_size:="[1280, 720]" -p pixel_format:=YUYV -p output_encoding:=rgb8

# 3. 손목 카메라
ros2 launch realsense2_camera rs_launch.py

# 4. 검출 컨테이너 (GPU면 device:=\"0\", CPU면 "cpu")
docker start rocycle-yolo
docker exec -d rocycle-yolo bash -lc \
  'source /opt/ros/jazzy/setup.bash && source /ros2_ws/install/setup.bash && \
   exec ros2 run object_detection recycle_detection --ros-args \
   -p model_path:=/models/recycle_best.pt -p device:=\"0\"'

# 5. 컨베이어
ros2 run recycle_robot conveyor_node

# 6. 제어 노드 (기본값이 시뮬레이션이므로 dry_run:=false 필수)
python3 -m rocycle_robot.tracking_pick_node --ros-args \
  --params-file src/rocycle_robot/config/tracking.yaml \
  -p vision.dry_run:=false -p voice.initial_state:=RUNNING
```

### DB · UI PC

```bash
cp .env.example .env                       # DB 접속 정보 수정, .env는 커밋하지 않음
python3 -m venv .venv && source .venv/bin/activate
pip install -r web_api/requirements.txt

python3 -m web_api.main                    # FastAPI (스키마 자동 적용)
ros2 run rocycle_robot db_bridge_node      # 다른 터미널, ROS 2 환경에서
```

- 관제 화면: `http://<DB PC IP>:8000/`
- 통계 화면: `http://<DB PC IP>:8000/statistics.html`
- API 문서: `http://<DB PC IP>:8000/docs`

### 테스트

```bash
python3 -m pytest -q test/
```

칼만 필터, 파지 타이밍, 평면 교차, 벨트 보정, 장애물, DB 브리지 변환, 웹 API 통계 구간을 단위 테스트로 확인합니다.

## 프로젝트 구조

```text
Rocycle/
├── rocycle_robot/              # ROS 2 패키지
│   ├── tracking_pick_node.py   #   운영 제어 노드 (추적 · 예측 · 파지 · 분류)
│   ├── geometry/               #   칼만 필터, 파지 타이밍, 평면 교차, 벨트 보정, 장애물
│   ├── db_bridge_node.py       #   /ui/state → FastAPI
│   ├── vision/  voice/         #   검출 설정 로더, 음성 명령 매핑
│   └── conveyor_node.py
├── config/                     # 추적 · 모션 · 그리퍼 · 분류 · 장애물 설정
├── calib_capture/              # 카메라 → 로봇 캘리브레이션 결과 (T_cam2base)
├── control_pc/                 # 관제 PC 검출 노드 · 컨베이어 노드
├── models/v6/                  # YOLO12s 학습 설정 · 지표 · 가중치
├── docker/                     # Dockerfile, entrypoint
├── web_api/  web_ui/  DB/      # FastAPI, 관제 · 통계 화면, PostgreSQL 스키마
├── voice_processing/           # STT 패키지
├── test/                       # 단위 테스트
├── handover/                   # 관제 PC 이관 · 캘리브레이션 안내 · 체크리스트
├── docs/                       # 설계 문서, 실측 기록, README 그림
└── 제출자료/                    # 요구사항 · 기능 명세 · 운영 · 결과 보고서
```

## 회고

- **임계값은 추정이 아니라 실측으로 정한다.** 사람이 당기는 속도를 추정해 세운 기준은 실제 당김을 놓쳤고, 당김과 처짐을 직접 재서 기준을 15 → 3mm/s로 다시 잡은 뒤 오탐 없이 인계됐습니다.
- **검증은 실제 동작 경로를 재현해야 한다.** 정지 상태 실험만으로는 원인을 센서 노이즈로 잘못 짚었고, 실제 동작을 재현해 측정 자세 차이가 원인임을 찾아 같은 캔의 무게 편차를 211g → 47g으로 줄였습니다.

## 상세 문서

- [결과물 및 보고서](제출자료/04_결과물_및_보고서.md)
- [기능 명세서](제출자료/02_기능_명세서.md)
- [운영 및 유지보수 문서](제출자료/03_운영_및_유지보수_문서.md)
- [캘리브레이션 안내](handover/캘리브레이션_안내.md)
- [실측 기록](docs/실측기록.md)

## 참고 자료

- [Doosan Robotics ROS 2](https://github.com/DoosanRobotics/doosan-robot2)
- [Doosan Robotics Programming Manual](https://manual.doosanrobotics.com/ko/programming-manual/3.3.0/publish/)
- [Ultralytics YOLO](https://docs.ultralytics.com/)
