import requests
from pysinewave import SineWave
import cv2
import numpy as np
import imutils
from ultralytics import YOLO
import torch
from collections import deque
import time

model_name = "yolo11n-pose.pt"
url = "http://10.25.52.126:8080/shot.jpg"

frame_width = 480
frame_height = 853

crooked_neck_threshold = 160

beep_timeframe = 100

def currMillis(args=None):
    return round(time.time() * 1000)

def detectPose(args=None):

    device = 0 if torch.cuda.is_available() else 'cpu'

    model = YOLO(model_name)

    sinewave = SineWave(pitch = 12)

    beepSeq = 0

    prevBeepMillis = 0


    while True:
        try:
            imgResp = requests.get(url)
            imgArr = np.array(bytearray(imgResp.content), dtype=np.uint8)
            frame = cv2.imdecode(imgArr, -1)
            frame = imutils.resize(frame, width=frame_width, height=frame_height)
            #print(frame.shape)

            results = model.track(frame, show=False, persist=True, device=device, conf=0.5, verbose=False)
            
            for result in results:
                keypoints = result.keypoints.xyn.cpu().numpy()

                nose = np.array_split(keypoints[0][0], 2)
                noseX = nose[0] * frame_height
                noseY = nose[1] * frame_width

                leftShoulder = np.array_split(keypoints[0][5], 2)
                leftShoulderX = leftShoulder[0] * frame_height
                leftShoulderY = leftShoulder[1] * frame_width

                rightShoulder = np.array_split(keypoints[0][6], 2)
                rightShoulderX = rightShoulder[0] * frame_height
                rightShoulderY = rightShoulder[1] * frame_width
                
                shoulderCenterX = (leftShoulderX + rightShoulderX) / 2

                leftHip = np.array_split(keypoints[0][11], 2)
                leftHipX = leftHip[0] * frame_height
                leftHipY = leftHip[1] * frame_width

                rightHip = np.array_split(keypoints[0][12], 2)
                rightHipX = rightHip[0] * frame_height
                rightHipY = rightHip[1] * frame_width
                
                hipCenterX = (leftHipX + rightHipX) / 2

                crookedNeckPoseMag = shoulderCenterX - noseX
                crookedTorsoPoseMag = hipCenterX - shoulderCenterX
                #print(crookedNeckPoseMag, crookedTorsoPoseMag)

                if crookedNeckPoseMag >= crooked_neck_threshold:
                    if crookedTorsoPoseMag > 0:
                        cv2.putText(frame, text='Bad neck and torso posture!', org=(10, 50), fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=1, color=(0, 0, 255), thickness=3, lineType=cv2.LINE_AA)
                    else:
                        cv2.putText(frame, text='Bad neck posture!', org=(10, 50), fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=1, color=(0, 0, 255), thickness=3, lineType=cv2.LINE_AA)
                    
                    sinewave.play()

                    # if currMillis() - prevBeepMillis >= beep_timeframe:
                    #     if beepSeq == 0:
                    #         beepSeq = 1
                    #         sinewave.play()
                    #     elif beepSeq == 1:
                    #         beepSeq = 0
                    #         sinewave.stop()
                    #     prevBeepMillis = currMillis()

                else:
                    cv2.putText(frame, text='Good posture!', org=(10, 50), fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=1, color=(0, 255, 0), thickness=3, lineType=cv2.LINE_AA)
                    sinewave.stop()

                frame = result.plot()

                cv2.imshow("Android_Cam", frame)

            if cv2.waitKey(1) == 27:
                break
        except Exception as err:
            print(f"Waiting for valid frame...{err}")

    cv2.destroyAllWindows()

def main(args=None):
    detectPose()

if __name__ == "__main__":
    main()
