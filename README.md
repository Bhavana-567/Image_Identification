Installation Requirements:
face_recognition + dlib often break on Python 3.11+(check python --version)
pip install numpy opencv-python Image_Identification 
Image_Identification depends on dlib.
Usually it installs automatically — but if it fails:
pip install dlib
