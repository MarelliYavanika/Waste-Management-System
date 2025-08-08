import cv2
import matplotlib.pyplot as plt
filename="cutieeeee.jpg"
img=cv2.imread(filename)
cv2.imshow("my cutieeeee",img)
cv2.waitKey(0)
cv2.destoryAllWindows()

filename=""

cap=cv2.videoCapture(filename)
while(1):
  ret,frame=cap.read()
  cv2.imshow("My Video",frame)
  k=cv2.waitKey(1)
  if k==27:
    break
cap.release()
cv2.destroyAllWindows()