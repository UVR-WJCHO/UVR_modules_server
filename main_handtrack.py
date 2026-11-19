"""main_handtrack 의 comm_hub 버전.

기존 main_handtrack.py 는 Hl2Manager(hl2ss 직접 스트리밍)로 RGB/depth 를 받고 UDP 로
결과를 되돌렸다. 이 버전은 통신을 **완전히 comm_hub 형태**로 바꾼다:

  수신: comm_hub(DEALER) 로 HL2DATA(HL2SensorPacket) 구독
        -> RGB(JPEG) + RGB정렬 depth(16bit PNG) + cam_to_world + intrinsics + timestamp
  송신: 결과(ServerResult)를 comm_hub UPLOAD(kw=SERVER_RESULT) 로 되돌림.
        hand pose 가 메인(gesture_idx 는 덤). hand 는 **absolute 3D 관절**(21x3 xyz, meters,
        PV 카메라 프레임)로, aligned depth 에서 얻은 실제 wrist depth + root-relative z 로
        서버에서 lift 한 값이다. 수신 프레임의 PV pose/intrinsics/timestamp 도 echo.

기존 main_handtrack.py 는 그대로 유지되며 이 파일은 별도다.

실행:
    conda activate uvr_integ            # 핸드/제스처 모델용 (torch 등)
    cd WiseUIServer
    python main_handtrack.py --host <브로커IP> --port 37001
"""
import sys
import os
import time
import argparse
from collections import deque
from queue import Queue, Empty
import threading

# WILOR mesh renderer 는 offscreen GL 필요 -> headless(디스플레이 없음)에서도 되게 EGL 기본 사용.
# (모델 import 전에 설정해야 pyrender/OpenGL 이 EGL 로 초기화됨. 이미 지정돼 있으면 존중.)
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import zmq

# modules/ 를 top-level 로 import 가능하게 (main_handtrack.py 와 동일)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "modules"))
# _utils/ (visualize 등) 도 top-level 로
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_utils"))
# protobuf 정의는 _comm/ 아래
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_comm"))
import hl2_data_pb2 as proto
from hub_client import (                       # noqa: E402
    HubClient, add_broker_args, KW_SERVER_RESULT)


# --- CONFIGURATION ---
GESTURE_CKPT_FILE = "gesture/checkpoint-40.tar"
FLAG_INTERACTION_DETECT = False  # object-aware gesture detection
FLAG_VISUALIZE_DEPTH = False     # True 면 Depth 창을 띄운다 (선택적 시각화)
FLAG_GESTURE = True              # True 면 gesture 인식 수행 (False 면 hand tracking 만)

# comm_hub 접속. 주소와 keyword 는 _comm/hub_client.py 가 갖는다
IDENTITY = b"HANDTRACK"

# Front RGB camera parameters (hand tracker 입력 크기)
PV_WIDTH = 640
PV_HEIGHT = 360

DEPTH_MAX_MM = 4000.0  # depth 표시 정규화용
# aligned depth 는 손목 '표면'을 찍지만 실제 wrist 관절은 그보다 안쪽(카메라에서 더 멂).
# 표면 depth 에 이 값을 더해 관절 중심 쪽으로 보정(~손목 두께 절반). 튜닝 가능.
WRIST_DEPTH_OFFSET_MM = 13.0
# depth 를 아직 한 번도 못 받았을 때 쓰는 손목 거리. 실측이 한 번이라도 들어오면
# 그 값으로 대체되고 다시는 쓰이지 않는다 — 기동 직후 몇 프레임을 더미로 버리지
# 않으려는 용도이지 측정값이 아니다.
DEFAULT_WRIST_MM = 400.0

# Depth image processing frequency
NUM_DEPTH_COUNT = 10  # Process depth once every N RGB frames

# Gesture sequence parameters
SEQ_LEN = 16
THRESHOLD_NUM = 5


# --- comm_hub 클라이언트 (수신 conflate + 결과 UPLOAD) ---


# --- 디코딩 헬퍼 ---
def decode_rgb(buf):
    if not buf:
        return None
    return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)


def decode_depth_m(buf, w, h):
    """16bit depth PNG(mm) -> float32 meters, (h,w) 로 resize. 없으면 None."""
    if not buf:
        return None
    d = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
    if d is None:
        return None
    if d.ndim == 3:
        d = d[:, :, 0]
    dm = d.astype(np.float32) / 1000.0
    if dm.shape[:2] != (h, w):
        dm = cv2.resize(dm, (w, h), interpolation=cv2.INTER_NEAREST)
    return dm


def decode_depth_aligned_mm(buf):
    """RGB-aligned depth PNG -> uint16 (H,W) mm, native PV 해상도(리사이즈 X). 없으면 None."""
    if not buf:
        return None
    d = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
    if d is None:
        return None
    return d[:, :, 0] if d.ndim == 3 else d


def _sample_wrist_depth_mm(depth_mm, u, v, win=3):
    """(u,v) 주변 window 의 유효(>0) depth 중앙값 mm. 없으면 None.

    최근접(min)을 쓰면 안 된다. 손목은 손과 배경의 경계에 있고 depth 센서는 경계에서
    flying pixel 을 만드는데, min 은 그 한 픽셀에 값 전체가 끌려간다. HL2 기록에서
    프레임간 손목 depth 가 최대 355 mm 뛰었다 — 중앙값은 1.0 mm 였다.
    """
    H, W = depth_mm.shape[:2]
    u = int(round(u)); v = int(round(v))
    y0, y1 = max(v - win, 0), min(v + win + 1, H)
    x0, x1 = max(u - win, 0), min(u + win + 1, W)
    if y0 >= y1 or x0 >= x1:
        return None                      # 손목이 이미지 밖이다
    valid = depth_mm[y0:y1, x0:x1][depth_mm[y0:y1, x0:x1] > 0]
    return float(np.median(valid)) if valid.size else None


def lift_pose_cam3d(outs_uvd, depth_mm, fx, fy, cx, cy, frame_wh, wrist_mm_fallback=None):
    """RGB uvd(21x3: u,v @640x360, z=root-relative mm) + aligned depth(mm)
    -> absolute 21x3 xyz (meters, PV 카메라 프레임 = OpenCV: +X右 +Y下 +Z앞).

    wrist(관절0) 픽셀의 aligned depth 로 실제 wrist depth 를 얻고, root-relative z 로
    나머지를 lifting 한다. `depth_mm` 이 None 이거나(그 프레임에 depth 가 안 왔다)
    손목 픽셀에 구멍이 나면 `wrist_mm_fallback`(직전 취득값)을, 그마저 없으면
    `DEFAULT_WRIST_MM` 을 쓴다 — depth 유무와 무관하게 3D 를 돌려주기 위해서다.

    `frame_wh` 는 intrinsics 가 정의된 해상도(=수신 RGB 크기). depth 는 다른 해상도로
    올 수 있으므로 샘플링 좌표는 depth 자신의 크기로 따로 환산한다.
    반환 (xyz 21x3 or None, fresh_wrist_mm or None)."""
    W, H = frame_wh
    sx = W / float(PV_WIDTH); sy = H / float(PV_HEIGHT)   # 640x360 -> intrinsics 해상도

    zw_fresh = None
    if depth_mm is not None:
        dh, dw = depth_mm.shape[:2]
        zw_fresh = _sample_wrist_depth_mm(depth_mm,
                                          outs_uvd[0, 0] * dw / float(PV_WIDTH),
                                          outs_uvd[0, 1] * dh / float(PV_HEIGHT))
    zw = zw_fresh if zw_fresh is not None else wrist_mm_fallback
    if zw is None:
        zw = DEFAULT_WRIST_MM   # 실측이 아직 없다 — 가정한 거리로라도 3D 를 만든다
    zc = zw + WRIST_DEPTH_OFFSET_MM   # 손목 표면 -> 관절 중심 보정
    out = np.zeros((21, 3), np.float32)
    for j in range(21):
        u = outs_uvd[j, 0] * sx
        v = outs_uvd[j, 1] * sy
        Z = (zc + (outs_uvd[j, 2] - outs_uvd[0, 2])) / 1000.0   # mm -> m
        out[j, 0] = (u - cx) / fx * Z
        out[j, 1] = (v - cy) / fy * Z
        out[j, 2] = Z
    return out, zw_fresh


def build_result(pkt, hand_flat, gesture_idx, target):
    """수신 프레임의 pose/intrinsics/timestamp 를 echo 해서 ServerResult 로 직렬화.
    hand pose 가 메인, gesture_idx 는 덤(-1=없음). target 은 받을 HL2(빈 문자열이면 모든 HL2)."""
    r = proto.ServerResult()
    r.target_device_id = target
    r.timestamp = pkt.timestamp
    r.cam_to_world.extend(pkt.cam_to_world)      # PV pose (16) echo
    r.fx = pkt.fx; r.fy = pkt.fy; r.cx = pkt.cx; r.cy = pkt.cy
    r.hand.extend([float(x) for x in hand_flat])
    r.gesture_idx = int(gesture_idx)
    return r.SerializeToString()


# --- MAIN ---
def main():
    ap = argparse.ArgumentParser(description="HL2 handtrack over comm_hub")
    add_broker_args(ap)
    ap.add_argument("--device", default=None,
                    help="처리할 HL2 의 clientIdentity(HL2DATA 의 source). 주지 않으면 모든 기기를 섞어 받는다")
    args = ap.parse_args()

    # 무거운 모델 import 는 여기서 (모듈 import 를 가볍게 유지 -> comm 계층 테스트 가능)
    from modules_hand import HandTracker_onnx
    from modules_gesture import GestureClassfier
    from modules_obj import ObjTracker
    from visualize import draw_2d_skeleton   # _utils/visualize.py

    # 1. Initialize Models
    try:
        hand_tracker = HandTracker_onnx()   # WILOR-ONNX
        hand_tracker.warmup(np.zeros((PV_HEIGHT, PV_WIDTH, 3), dtype=np.uint8))

        track_gesture = GestureClassfier(
            ckpt=f"./pretrained/{GESTURE_CKPT_FILE}",
            seq_len=SEQ_LEN, model_opt=1) if FLAG_GESTURE else None
        track_obj = ObjTracker() if FLAG_INTERACTION_DETECT else None
    except Exception as e:
        print(f"Error initializing models: {e}")
        return

    # 2. comm_hub 연결
    hub = HubClient(args.host, args.port,
                    result_kw=KW_SERVER_RESULT, identity=IDENTITY,
                    from_source=args.device.encode() if args.device else None)
    target = args.device or ""      # SERVER_RESULT 의 target_device_id. 비어 있으면 모든 HL2 가 반영한다

    # 3. Visualization
    cv2.namedWindow('Prompt')
    cv2.resizeWindow(winname='Prompt', width=500, height=500)

    # 4. State
    idx_depth = 0
    flag_cooldown = False
    t_cooldown = 0.0
    last_sent_gesture = None   # 마지막으로 서버에 보낸 제스처 (cooldown 은 이것과 같을 때만 적용)
    queue_righthand = deque([], maxlen=SEQ_LEN)
    prev_gesture = None
    gesture_cnt = 0
    valid_gesture = None
    valid_gesture_idx = -1
    debug_pose = np.ones((21, 3))
    last_wrist_mm = None   # 직전 성공한 wrist depth(mm) — 샘플 실패 시 폴백

    try:
        while True:
            idx_depth = (idx_depth + 1) % (NUM_DEPTH_COUNT + 1)
            flag_depth = (NUM_DEPTH_COUNT > 0 and idx_depth == 0)

            # 5. 수신 (comm_hub, 최신 프레임)
            data = hub.get_latest(timeout=1.0)
            if data is None:
                continue
            pkt = proto.HL2SensorPacket()
            pkt.ParseFromString(data)

            color = decode_rgb(pkt.image_data)
            if color is None:
                continue
            # 미터 depth 는 Depth 창과 물체 인식에만 쓴다. 둘 다 꺼져 있으면 디코딩하지 않는다
            depth = (decode_depth_m(pkt.depth_data, PV_WIDTH, PV_HEIGHT)
                     if flag_depth and (FLAG_VISUALIZE_DEPTH or FLAG_INTERACTION_DETECT) else None)
         

            if FLAG_VISUALIZE_DEPTH and depth is not None:
                depth_norm = np.clip(depth / (DEPTH_MAX_MM / 1000.0), 0, 1)
                depth_vis = cv2.applyColorMap((depth_norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                depth_vis[depth <= 0] = 0   # 무효 depth 는 검정
                cv2.imshow('Depth', depth_vis)

            color_resized = cv2.resize(color, dsize=(PV_WIDTH, PV_HEIGHT), interpolation=cv2.INTER_AREA)


            # 6. Hand
            outs = hand_tracker.run(np.copy(color_resized))  # uvd_right
            if not isinstance(outs, np.ndarray):
                valid_gesture = None
                valid_gesture_idx = -1
                gesture_cnt = 0
                # 손 미검출: 더미 pose + -1 (pose/ts/intrinsics 는 echo)
                hub.send(build_result(pkt, debug_pose.flatten(), -1, target))
                cv2.waitKey(1)      # 손이 없을 때도 창 이벤트를 처리해 창이 멈추지 않게 한다
                continue

            # 7-9. Gesture recognition (optional, FLAG_GESTURE)
            if FLAG_GESTURE:
                # 7. Gesture sequence
                angle_label = track_gesture._compute_ang_from_joint(outs)
                data_seq = np.concatenate([outs.flatten(), angle_label])
                queue_righthand.append(data_seq)

                # 8. Interaction (object-aware)
                flag_gesture = False
                if FLAG_INTERACTION_DETECT and flag_depth and depth is not None and track_obj is not None:
                    uv_wrist = outs[0, :2].astype(int)
                    if 0 <= uv_wrist[1] < PV_HEIGHT and 0 <= uv_wrist[0] < PV_WIDTH:
                        d_wrist = depth[uv_wrist[1], uv_wrist[0]]
                        obj_nearby_list = track_obj.detect_objs_no_cnt(color_resized, depth, d_wrist)
                        if len(obj_nearby_list) > 0:
                            palm_points_2d = outs[[0, 4, 8, 12, 16, 20], :2]
                            palm_uv = np.mean(palm_points_2d, axis=0)
                            for obj_nearby in obj_nearby_list:
                                cx, cy = (obj_nearby[0] + obj_nearby[2]) // 2, (obj_nearby[1] + obj_nearby[3]) // 2
                                distance = np.sqrt((cx - palm_uv[0]) ** 2 + (cy - palm_uv[1]) ** 2)
                                if distance < 70.0:
                                    flag_gesture = True
                                    break
                else:
                    flag_gesture = True

                # 9. Gesture classifier
                gesture = None
                if flag_gesture and len(queue_righthand) == SEQ_LEN:
                    gesture_idx, gesture = track_gesture.run(queue_righthand)
                else:
                    gesture_idx = -1

                if prev_gesture == gesture and gesture != 'Natural' and gesture is not None:
                    gesture_cnt += 1
                else:
                    gesture_cnt = 0
                
                prev_gesture = gesture

                if gesture_cnt > THRESHOLD_NUM:
                    valid_gesture = gesture
                    valid_gesture_idx = gesture_idx
                    gesture_cnt = 0
                elif gesture_cnt == 0:
                    valid_gesture = None
                    valid_gesture_idx = -1
            else:
                # gesture 인식 off: hand tracking 만, gesture 는 없음
                valid_gesture = None
                valid_gesture_idx = -1

            # 10. Visualization
            vis_color = draw_2d_skeleton(color_resized.copy(), outs[:, :2])
            if valid_gesture is not None and valid_gesture != "Natural":
                cv2.putText(vis_color, f'{valid_gesture.upper()}', org=(20, 50),
                            fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=2, color=(0, 0, 255), thickness=3)
            cv2.imshow("Prompt", vis_color)
            cv2.waitKey(1)

            # 11. 결과 return — aligned depth 로 lift 한 absolute 3D hand pose(메인) + gesture_idx(덤)
            # depth 가 안 온 프레임이어도 직전 wrist depth 로 lift 한다. depth 유무가
            # 리턴을 좌우하면 HL2 쪽에서 손이 끊겨 보인다.
            depth_mm = decode_depth_aligned_mm(pkt.depth_data)   # lift 용 (native PV 해상도, mm). 손을 찾은 프레임만
            hand3d, zw_fresh = lift_pose_cam3d(
                outs, depth_mm, pkt.fx, pkt.fy, pkt.cx, pkt.cy,
                (color.shape[1], color.shape[0]), last_wrist_mm)
            if zw_fresh is not None:
                last_wrist_mm = zw_fresh   # 실측했을 때만 갱신(스케일 drift 방지)

            if time.time() - t_cooldown > 1.0:
                flag_cooldown = False

            # 같은 제스처는 1초 cooldown. 직전에 보낸 것과 다른 제스처면 cooldown 무시하고 바로 보낸다
            if (valid_gesture is not None and valid_gesture != "Natural"
                    and (not flag_cooldown or valid_gesture != last_sent_gesture)):
                out_idx = valid_gesture_idx
                flag_cooldown = True
                t_cooldown = time.time()
                last_sent_gesture = valid_gesture
                print(f"Sending gesture: {valid_gesture}")
            else:
                out_idx = -1

            # 손을 찾은 프레임은 항상 3D 로 나간다. 더미(전부 1.0 = "유효하지 않음")는
            # 손 미검출일 때만 쓴다.
            hub.send(build_result(pkt, hand3d.flatten(), out_idx, target))

    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"An error occurred in the main loop: {e}")
    finally:
        print("Cleaning up resources...")
        hub.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
