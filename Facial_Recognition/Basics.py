import cv2
import numpy as np
import face_recognition

#load images
imgSteve = face_recognition.load_image_file('ImagesAttendance/Steve Jobs_.jpg')
imgSteve = cv2.cvtColor(imgSteve, cv2.COLOR_BGR2RGB)

imgTest = face_recognition.load_image_file('Images/Steve_jobs_2.jpg')
imgTest = cv2.cvtColor(imgTest, cv2.COLOR_BGR2RGB)

#create frames on pictures for identification
faceLoc = face_recognition.face_locations(imgSteve)[0]
encodeSteve = face_recognition.face_encodings(imgSteve)[0]
cv2.rectangle(imgSteve, (faceLoc[3],faceLoc[0]), (faceLoc[1],faceLoc[2]),(255,0,255),2)

faceLocTest = face_recognition.face_locations(imgTest)[0]
encodeTest = face_recognition.face_encodings(imgTest)[0]
cv2.rectangle(imgTest, (faceLocTest[3],faceLocTest[0]), (faceLocTest[1],faceLocTest[2]),(255,0,255),2)

#compares using 180 different points
results = face_recognition.compare_faces([encodeSteve], encodeTest)
faceDis = face_recognition.face_distance([encodeSteve], encodeTest)
cv2. putText(imgTest, f'{results} {round(faceDis[0], 2)}', (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)



cv2.imshow('Steve Jobs', imgSteve)
cv2.imshow('Steve Jobs Test', imgTest)
cv2.waitKey(0)