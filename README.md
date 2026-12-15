
FACE MASK DETECTION USING CLASSICAL MACHINE LEARNING
Lab 14: Complex Computing Activity
Instructor: Engr. Hamza Farooqui
Group members: Nimra Iftikhar (24F-AI-111),Omaima Arshad (24F-AI-119),Amna Khan (24F-AI-126),Zavesh Raza (24F-AI-137)
GitHub: https://github.com/zaveshraza10-hash/facemask-ml
1. Introduction:
Face masks became a common safety measure in public spaces, and checking compliance by hand does not scale. This project builds a system that looks at a face image or a live webcam frame and decides whether the person is wearing a mask. Most mask detectors rely on deep learning. We deliberately used classical machine learning instead: hand-crafted image features fed into traditional classifiers. This let us apply the algorithms from our lab course directly, compare them fairly, and keep the final model small enough to run in real time on a laptop CPU.
2. Lab Concepts Integrated:
The lab manual requires at least three distinct concepts from Labs 1 to 12. This project integrates five:
Lab	Concept	Where it is used in the project
Lab 1	Data preprocessing and feature scaling	Image resizing, histogram normalization, and StandardScaler in the Logistic Regression and SVM pipelines (mlfeatures.py, trainml.py)
Lab 3	Logistic Regression	Baseline classifier (max_iter = 2000)
Lab 5	Random Forest	Ensemble classifier with 200 trees
Lab 6	Support Vector Machine	RBF-kernel SVM, which became the best model
Lab 12	Real-time classification overlay	Webcam pipeline that classifies frames live and shows the result on screen (detectrealtimeml.py)

3. System Architecture and Pipeline:
The system has an offline training stage and an online detection stage. Both use the same feature extractor, so live frames are processed exactly like the training images. Training selects the model on validation accuracy and tests it once; the live script loads the saved model.
 
Figure 1: System architecture for training and live detection
4. Dataset and Preprocessing
The dataset is organised into two class folders, withmask and withoutmask, and contains roughly 7,500 images. The classes are almost perfectly balanced (about 3,700 and 3,800 images), so accuracy is a fair metric and no resampling was needed.
 
Figure 2: Class distribution of the dataset
Every image goes through the same feature extraction steps (ml_features.py):
1.	Resize to 64 × 64 pixels so all feature vectors have the same length.
2.	HOG (Histogram of Oriented Gradients) on the grayscale image (8 × 8 cells, 16 × 16 blocks, stride 8, 9 bins). It captures edges and shapes, such as the outline of a mask, and gives 1,764 values.
3.	HSV colour histograms: 16 bins for each of the H, S and V channels, normalized to sum to 1. They capture colour information that HOG ignores and give 48 values.
4.	The two parts are concatenated into one 1,812-dimensional vector.
For Logistic Regression and SVM, features are also standardized with StandardScaler inside a scikit-learn pipeline, so the scaler is fitted on training data only and nothing leaks from the validation or test sets.
5. Model Design and Training:
The data was split 70% / 10% / 20% into training, validation and test sets, stratified by class, with random_state = 42 for reproducibility. Three models were compared:
Model	Configuration
Logistic Regression	StandardScaler + LogisticRegression(max_iter = 2000)
Random Forest	RandomForestClassifier(nestimators = 200, randomstate = 42)
SVM (RBF)	StandardScaler + SVC(kernel = "rbf", C = 10, gamma = "scale")
The validation set was used only to choose the best model. The test set was used once at the end, so the final score is an honest estimate on unseen images.
6. Results:
On the validation set, Logistic Regression reached 83.33%, Random Forest 89.81% and the SVM (RBF) 91.14%, so the SVM was selected. The linear model struggles with the 1,812-dimensional, non-linear feature space, and the RBF kernel beats Random Forest by about 1.3 points because it can model a curved decision boundary.
 
Figure 3: Validation accuracy of the three models
On the 1,511 unseen test images, the SVM classified 1,377 correctly, an overall test accuracy of about 91.1%, which closely matches its validation score. The confusion matrix and per-class metrics are shown below.
 
Figure 4: Confusion matrix on the test set	with_mask
Precision 90.5%, recall 91.7%
without_mask
Precision 91.8%, recall 90.6%
Errors: 62 and 72, balanced between the two classes.
Test and validation scores agree, so the model is not overfitting to the validation set, and the balanced errors show it has no strong bias toward either class.
7. Real-Time Detection:
The script detectrealtimeml.py (Lab 12 integration) loads the saved maskdetectorml.joblib model, reads frames from the webcam, applies the same extract_features() function used in training, and displays the predicted label on the live video. Because the final model is a lightweight SVM working on small 64 × 64 inputs, prediction is fast and needs no GPU.
8. Challenges, Limitations and Ethics:
•	Hand-crafted features have a ceiling. HOG and colour histograms are sensitive to lighting, camera angle and unusual mask colours; a CNN would likely exceed 91%.
•	Colour dependence. Masks that match skin tone, or scarves and hands covering the face, can mislead the colour features.
•	Binary decision only. A mask worn below the nose is counted as one of the two classes.
•	Dataset bias and training time. Accuracy may be lower for groups or camera conditions that are under-represented, and SVM training on 1,812 features takes a few minutes.
•	Privacy and fairness. The system is educational: it does not identify people or store frames. Any real deployment should be tested on diverse faces and should not penalize individuals using a model that is wrong about 1 time in 11.
9. Setup and Run Instructions:
Requirements: Python 3.9 or later, a webcam for real-time mode, and any modern CPU (no GPU needed). Place the dataset as dataset/withmask and dataset/withoutmask, then run the commands below (Windows). Dependencies in requirements_ml.txt: opencv-python, scikit-learn, numpy, matplotlib, seaborn and joblib.
git clone https://github.com/zaveshraza10-hash/facemask-ml
cd facemask-ml
python -m venv venv
venv\Scripts\activate
pip install -r requirements_ml.txt
python train_ml.py
python detect_realtime_ml.py

10. Conclusion and Future Work:
We built a complete mask detection pipeline, from raw images to a real-time demo, using classical machine learning. An RBF-kernel SVM on HOG and colour-histogram features performed best, reaching about 91% accuracy on unseen test data. Future work includes a third class for incorrectly worn masks, a small CNN or transfer learning for comparison, and data augmentation to handle lighting and angle changes.
