import cv2
import numpy as np
import os
from datetime import datetime
from PyQt5.QtCore import QThread, pyqtSignal, pyqtSlot, QTimer, QDateTime, Qt
import time

class chupanh():
    def init(self,url,index=0):
        self.url=url
        self.cam=index
    def run(self):
        start=time.time()
        cap = cv2.VideoCapture(self.url)

        ret, frame = cap.read() 
        date=datetime.now()
        filename=r'C:\Users\CSD\Desktop\checkhing\Images\Cam_%s_%s%s%s-%s%s%s.jpg'%(self.cam,date.year,date.month,date.day,date.hour,date.minute,date.second)
        cv2.imwrite(filename,frame)
        stop=time.time()
        end=stop-start
        print(end)
        return filename

