Welcome to the DDGAN-DEEP-DENSE-GENERATIVE-ADVERSARIAL-NETWORKS-FOR-IMPROVEMENT-IN-ECG-CLASSIFICATION wiki!

ABSTRACT: 
The paper discusses that a Deep dense Generative adversarial Network based on a large volume, could identify cardiac arrhythmias accurately than the physicians, due to significant developments in the field of deep learning. In addition, feature extraction has historically been believed to be an important part of Electrocardiography (ECG) beat recognition; After all, previous studies have found deep neural networks can directly perform the task of extracting features from the data itself. A huge amount of training data is needed to utilize deep learning models besides ones precision as well as feature extraction, which, in the case of individual studies, is not practical. The present study aims to analyze the ECG Arrhythmia Classification by using Deep Dense Generative Adversarial Networks (DDGAN). We propose a Deep Dense Generative Adversarial Network (DDGAN) architecture that can be trained to generate ECG signals which are similar to real ECG signals observed in the data. Results showing that all heart-beat types, applying a sequence-based approach significantly improve AUC on our test set. We attribute this improvement to the inherent ability of the GAN architecture towards considering the temporal structure of the signal. The fully connected architecture does not inherently consider this structure, and thus, when such structure is informative (as is clearly the case in ECG), suffers from degraded performance. We compare kernel principle component analysis-incremental super vector regression d (KPCA-ISVR), Discreet wavelet transform incremental super vector regression (WT-ISVR) and General sparsed neural network(GSNN) with our method GAN. It is concluded by comparing it is explained that our DDGAN method is better than these two methods with an overall 97.44% percent accuracy. We show that the performance of sequence-based models is significantly improved by using a synthetic example, generated using DDGAN, to augment the labeled training data.

Keywords: Deep Dense Neural Network, Generative Adversarial Network, Arrhythmia, Electrocardiography, Short-term Fourier transform.. 


1.INTRODUCTION 
 	Electrocardiography (ECG) is a non-invasive technique needed to accurately diagnose and monitor cardiac abnormalities, arrhythmias, and functional disorders. The heart rate consists of sequences of electric depolarization-repolarization and represents the variation of the heartbeat over time. Acute functional urgent situation such as acute myocardial ischemia as well as acute rhythm abnormalities may be demonstrated by some deviation the heart rhythm and the morphological sequence of the heart beats even though collected either by ECG.. That means arrhythmia. In an effort to achieve high efficiency in the classification of the ECG, several experiments were carried out [9]. These models have been used to decrease errors in perception, namely by detecting life-threatening arrhythmias. During the investigation of non-life - threatening arrhythmias, automated ECG analysis can also minimize interpretation time by various medical staff. [18].
 	Many Techniques for identification of a ECG nowadays adopt specific classical supervised machine learning techniques. Over the ECG wavelet, they conduct feature engineering and then apply a supervised learning algorithm to predict the class. Most ECG classification techniques today focus on the utilization of conventional, managed AI strategies [10]-[1]-[12] and manual component building. Of late, profound learning models[13] have been effectively applied, and best in class results have been accomplished, diminishing the requirement for include designing. Practically speaking, be that as it may, none of these techniques have had the option to scale well over the sorts of ECGs of various patients [14]. The changing idea of the elements and morphological attributes of the ECG signal is fundamentally extraordinary across patients and emphatically relies upon the state of being of the patient. Given the high inconstancy among patients and the interior changeability of heartbeat classification for similar patients, there was a constrained structure of profound ECG models that could be used.
 	GANs are a class of AI calculations utilized in unaided AI, normally executed across two profound networks (a generator and a discriminator). Inside a loose situation framework, the two networks are contending with one another. At 557, the generator is enticed to become familiar with an idle portrayal of dispersion so that the discriminative system, prepared to separate between cases from the genuine appropriation of information and those Formed by that of the generator, would lose a great deal. Since the subject's ECG signals are not arranged, it is beyond the realm of imagination to expect to prepare  GAN on a particular type of the patient's class of arrhythmia. [19].
 	Electrocardiography (ECG) is a non-interfering device that is utilized to close and screen cardiovascular irregularities, utilitarian wrecks, and heart arrhythmias. One can observe every heartbeat as an ECG-standard diversion movement. These avoidances mirror the advancement of time at the focal point of the electrical improvement which starts muscle compression. Something else, the cardiovascular cycle is known as a full heartbeat, the time period starting with atrial constriction and closure with ventricular unwinding. The ECG signals are produced by wave P, complex QRS, and wave T. As appeared in fig.1 [17], the standard heartbeat and the ECG signal. The primary boundaries of a typical beat in a heart incorporate shape, P wave recurrence, complex QRS, T wave, and R-R span. The varieties in these boundaries propose a heart condition that can happen for some reason. The two periods of the sporadic beat are typically called arrhythmia, and a few arrhythmias are unsafe for patients.



In this work our contribution is twofold: first, we present an algorithm for generating ECG signals synthetically using GANs. We show that using the generated instances improves ECG classification significantly using state-of-the-art deep learning techniques. We believe this is the first attempt to apply GAN methods to the classification of ECGs. To the extent we might know, this is the essential application where it gave the idea that the events made by GANs improved oversaw classification assignments outside the combination space.

2.RELATED WORK
 	Current state-of-the-art performances achieved in common ECG classification issues through deep learning techniques have inspired researchers to apply these strategies to the medical applications such as image and signal processing field. From this context, used Convolutional Neural Network (CNN) [2], primarily Long Short Term Memory Networks (LSTM) [1], and Recurrent Neural Networks (RNN), deep learning approaches were shown significant improvement in biomedical signal  field. The fact that a Neural Network (NN) can automatically learn complex representative features directly from the data has become key benefits of using Deep Neural Networks, thereby removing the need to use manual extraction of features. The use of these achievements gives the opportunity to design self-learning systems that take ECG signals as prediction of input and output arrhythmia class, while effectively and efficiently analyzing the deep features. One more benefit that use DNN is that providing greater precision and improved results in the classification of fine-grained ECG signals in the presence of limited data [19].
In [3] proposed the highly accurate patient-specific ECG classification and monitoring system based on a 1-dimensional CNN approach. This technique fusing extracted features and classification into a unified learner. Performance evaluation of classification can be measured over the MIT/BIH arrhythmia dataset. The accuracy of the state-of-the-art method was highest.
In [4], it was shown that a 161 layered deep CNN was proposed to classify the ECG signal into four different classes. Feature extraction is based on Dense Net and classification via SVM. The overall accuracy of the proposed system is 97.23%. Saeed Saadatnejad et. al. was proposed an ECG classification algorithm for real-time cardiac monitoring on wearable personal devices based on the LSTM recurrent neural networks for ECG classification but limited processing capacity. [5]. Junli Gao et. al. was proposed the LSTM RNN model with the focal loss to solve the problem of imbalance of the ECG dataset to accurately classify ECG beats. This method was developed in telemedicine to help the cardiologists into highly precise diagnosing ECG signals. [6]. Golany et. al. proposed an algorithm for synthetically generating the ECG signal based on the Generative Adversarial Networks for improves the ECG classification performance [7].
We present a structure in research work that needs no patient-specific data.  First of all, through a synthetically produced patient-specific ECG, we learn to GAN-based novel structure. We first adapt GAN to function to generate true ECG signals and then demonstrate how to respond it to a particular patient. These are being used to train the individual patient on a learning model.

3.METHODOLOGY
 	Categorization of arrhythmia on the basis of deep learning usually involves three basic phases: Filtering, Mapping and identification. The full ECG signal contains disturbance. This disturbance needs to be eliminated from the ECG signal when the signal is Filtered[18].
3.1 Zero Phase Low-Pass Filtering: Prior to extracting the unique attributes of the ECG signals from the given dataset, it is essential to filter the total ECG signal in order to eliminate the noise. Among all of them the early research on noise removal in ECG, the easiest and most commonly used is the use of zero phase low pass filters[8]. following figure shows filtering result. Blue ECG is Original ECG and Red is baseline removed signal

 
Figure 2: Original Filtered ECG

3.1 Time Frequency (TF) Mapping: 
 	For further processing purpose, ECG Signal Progression into 2D ECG is carried out using STFT.
After filtering, the STFT has been used to achieve a time-frequency coefficient grid for each segment of 6s. The coefficient magnitude sequence was then processed as the classifier model input. The main premise in STFT append a time frame towards ECG beat and reshape frequency to achieve a time varying signal spectogram that could represent TF Coefficient.
The STFT of a given ECG beat can be illustrate as:
                                                               (1)
where w(t) is the window function. 
	Proposed method then introduced a STFT Transform of Following specification.
Hamming window is  250 samples in length. Frame overlapping us kept 240. 0.5Hz is the resolution of the frequency, and  the 0.08 second is the resolution of  time. 0-62.5 Hz and 0-6 s  are the frequency and time ranges respectively. 125×75 is a size in the TF sequence which is successively generated to achieve high dimensionality representation learning. TF mapping is shown in following Figure.
 
Figure 3: TF mapping of ECG Beat


3.3 Generative Adversarial Network (GAN) for ECG:
 	The GAN methodology includes 2 segments, first ever Generator and the second Discriminator. The primary objective of GAN is to create false data that made it hard for the discriminator to identify false or real data. The random noise vector c is the input of the generator.   Generator enables c to interpret the real data and generated fake data. Generator gives both real and fake input data. Discriminator is efficiently identify the real and fake data [18]

3.3.1 Proposed Deep Dense GAN(DDGAN):
 	In this section, deep learning-based Deep Dense ECG GAN framework for classifying the ECG signal is introduce.
Design of  the proposed DDGAN framework for classifying the ECG beats as follows. 
Let, EB(n)=[〖eb〗_1,….,〖eb〗_n]is TF mapped ECG signal and divided into ECG beats, where,eb1={e1,…..e100} is the voltage value of ECG signal. It represent the 200 millisecond before R-peak and 400 milliseconds after R-peak, where sampling frequency is 360 sample/sec. The entire ECG beats are taken from same type of arrhythmia.

Generator:
 	 D(eb|z,θ_D ) trying to estimate the primary ECG heart beat classes’ distribution p(eb|YW) and generate the ECG beats with waves W and most likely from class Y. We alter the classic GAN architecture with improved loss function. 
Discriminator: 
 	The main Objective of discriminator D(G(c),〖eb〗_1,θ_D )is recognize the real Class of the ECG beats eb and fake ECG beat G(c)accurately. D(eb)is the output of single scale that represent probability of eb.

Mapping of Binary Classification to One-vs-All:
 	Traditional GAN is Binary Classification technique. Binary classification is the tasks where ECG beat classification are assigned to exactly one of the two classes either real or fake. Multi-class ECG classification is the tasks in which ECG signal are assigned to remaining 15 classes. One-vs-All is a probabilistic strategy for the use of binary classification algorithms for multi-class classification. It separates different the multi-class ECG set of data in to the numerous binary classification problems. A binary classifier would then be prepared on each binary classification issue, and decisions are made based using a more confident framework.

 
Figure 4a: Architecture of Proposed Model (Generator)

 
Figure 4b: Architecture of Proposed Model (Discriminator)

 	Generator G and discriminator D are the two opponents: Generator G are try to fit p(eb|YW) successively. and generator create the real ECG beats of appropriate ECG class to deceive the discriminator. Discriminator D try to detect either ECG beats are real.Basically G and D are the two player min-max game with value functionV(G,D).

〖min〗_G 〖max〗_D  V(D,G)= E_(x~pdata(x)) [log⁡〖D(x)]+ E_(z~pdata(z) ) [log⁡(1-D(G(z) )]〗                                                                (2)
 	Equation 2 represents the optimal parameter of generator and discriminator by optimizing the value of function V(G,D). In each steps, discriminator D is trained with positive samples and generator G trained to negative samples from p(eb|Y) and G(eb|Y;θ_G)respectively. 
 	The generator comprises of six layers as well as the discriminator includes of seven layers. Three convolutionary layers together with single activation including its LeakyReLU and at the end one activation of a tanh create the generator. Similarly, two convolutionary layers with LeakyReLU activations as well as  one fully-connected SoftMax layer just at end make the discriminator. Dense layer is attached as well. The dropout rate for Dropout layers is kept to 0.3. It will help to decrease the impact of over-fitting.
 	TF mapped matrix is used as a input of the Convolutional neural network:  
X=[x_1,x_2,…x_k]
 	in this k denotes of the ECG coefficient per computation. For attempt to accelerate the integration with framework, the Max-Min Normalization is suggested, through which the variables for each data dimension are sequentially reshaped and normalised to [0, 1] range:
x=[(x-min)/(max-min)] 
 	Min indicates the  minimum whereas max indicates the  maximum value at each column. Then two dimensional data by restructuring deep attributes into 13 by 13 matrix order in convolution is generated. The output of the jth feature map on the ith unit of the l convolution layer is:
x_i^(l,j)=σ[b_j+∑_(a=1)^m▒w_a^j  x_(i+a-1)^(l-1,j)]
where, bias term for jth feature is indicated with bj, m indicate kernel size, j a w is the weight of jth feature map and ath filter index and activation function is indicated by σ.

 
	Figure 5: Final Layer of Discriminator of DDGAN	

 
Figure 6: Final Layer of Discriminator of DDGAN

 

Table:1 Different Layer of Generator & Discriminator
Layer	Generator	Discriminator
0	Input 2D matrix	Input 2D STFT Matrix (Generated and original data)
1	Fully- Connected	Convolution 2d-64
2	Reshape	Dropout Layer
3	Convolution  2d-64	Convolution 2d-64
4	Up Sampling 2D	Dropout layer
5	Convolution 2d-32	Flatten  layer
6	Convolution 2d-1	Dense  layer
7	-	Fully- Connected Layer












Loss Function:
 	 The Loss function of discriminator is sum of two cross-entropy function H
Loss (D)= H(〖real〗_eb,1)+ H(〖eb〗_1,0)=[-1 ×log⁡D (〖real〗_eb )-(1-1)  log⁡(1-D(〖eb〗_real ) ) ]+ [-0 ×logD (〖eb〗_g )- (1-0)  log⁡(1-D(〖eb〗_g ) ) ]
= -log D(〖eb〗_real )- log (1-D(〖eb〗_g )
 	Where, 〖eb〗_g~ pdata(eb) i.e. 〖eb〗_real is an ECG beats taken from real training dataset and 〖eb〗_gis an ECG beats generated from generator G.

Time Complexity:
Time Complexity of the system among all convolution layers 
O(∑_(l=1)^d▒〖n_(l-1).s_1^2 〗.n_1.m_1^2) 
 	here convolutional layer index is indicated as 1, and convolutional layers number is indicated by d. Total used filters numbers in the l th layer is n, and it is also known as the number of input channels of the l th layer. Spatial size of the filter  is s whereas spatial size of output feature map is m. Its time cost with fully - connected layer as well as pooling layers is always 5-10 percent computational time, that were not included in abovementioned composition.
 	Following Figure shows the training performance of proposed DDGAN w.r.t. Epochs, initially model performance increase with epochs then it remains constant.

 
Figure 7: Training Accuracy of DDGAN vs epochs

 
Figure 8: Training Error of DDGAN vs epochs


 Dataset: 
 A] MIT-BIH Arrhythmia Dataset :
 	The MIT-BIH Arrhythmia Dataset includes 48 half-hour snippets of two-channel  ECG recordings from 47 subjects by the BIH Arrhythmia Research lab among 1975 and 1979. Twenty-three ECG signals were randomly selected from  24-hour  ECG recordings gathered from a mixed sample in Boston's Beth Israel Hospital; The rest 20 ECG Signals were chosen within the same series to include less familiar but statistically meaningful arrhythmias which would not be particularly poorly defined in a tiny random sample. AAMI characterizes the five validated clinical classes in the MIT/BIH data, with 15 arrhythmias interpret in these five classes.[20];
B] Clinical Dataset:
 	For analysis purpose, ECG signals have been collected from the Private Hospital. The database collected with the ECG signals is characterized below.
1] The ECG recordings were from 60 patients: 26 females (age: 24-54) and 34 males (age: 29-58). 
2] The ECG recordings have 15 types of cardiac dysfunctions 
 3] All ECG recordings were sampled at a sampling frequency of 360 Hz and a gain of 200 [adu / mV]. 
4] For the analysis, 1000, 10-second (3600 samples) segments of the ECG signal were randomly choosed.
 5] Data are in Excel format; we convert those data to MATLAB Format.

 	The proposed method is Tested on MIT-BIH Arrhythmia Database[21]  in our investigation, which incorporates numerous normal and perilous arrhythmias. By Splitting MIT-BIH data and Clinical data into 10 seconds we generate samples. For testing purposes, we took 1500 samples.

4. PERFORMANCE ANALYSIS
TRUE POSITIVE (TP): Total correctly retrieved Samples of Current Class (Out of 100) 
TRUE NEGATIVE (TN): Total correctly retrieved samples of remaining class (Out of 1400) 
 FALSE POSITIVE (FP): Total incorrectly retrieved Samples of Current Class (Out of 100)
TRUE NEGATIVE (TN): Total correctly retrieved samples of remaining class (Out of 1400) 
Accuracy = [TP + TN] / [P + N]
False Positive Rate= [FP] / [N]
Specificity= [TN] / [N]
Sensitivity= [TP] / [P]
False Negative Rate= [FP] / [P]

4.1. Result Analysis
 	After  sampling and pre-processing operation of ECG signals, a full segment of ECG dataset is required.  It is recommended that every ECG segment be categorized into the five distinct classes that incorporate it: N S, V F, Q arrythmia. The presented scheme defines the 5 distinct classes. 
ECG segment classes:
1]  Normal: N
2]  Supraventricular Ectopic ECG: S
3]  Ventricular Ectopic ECG: V
4]  Fusion of ventricular and normal ECG: F
5]  Fusion of Paced and Normal: Q

1]  Normal:
During the Right bundle branch block (RBB) , the right ventricle(RV) is not directly activated by the impulses are transmitted through the RBB. After all, the LV itself is normally activated by the left bundle branch (LBB). Such signals can then commute through the myocardium of the LV to the RV and thus depolarize the RV [17]. The QRS complex often illustrates an additional deflection that represents the rapid depolarization of the LV followed by a sluggish depolarization of the RB of the ECG Signal from the coupled set of data shown below.
\ 
Figure 9: Right bundle branch block
2]  Nodal premature 
Premature atrial contraction usually happens whenever the emphasis in the atrium (not the sinoatrial node) produces an action potential prior to the next routine SA node action potential. Ectopic, occurring outside of the SA node, and thus the P wave morphology would be different from the normal P wave sine morphology. The premature nodal ECG specimen from the cumulative set of data can be seen here.
 
Figure 10: Nodal premature
3]  Premature ventricular complexes
contractions (PVCs) are caused by ventricular myocardium in a range of situations. PVC is frequent in a wide range of populations. This includes patients without structural heart disease including those with any type of heart disease, regardless of the severity of the disease. The framework to PVC diagnosis, along with data on the prognosis, would be described in this. Conversation of prevalence, processes, treatment response and strategy to clinical assessment in patients with known or suspected PVCs, as well as the evaluation of supraventricular premature beats, are considered separately. The premature ECG contraction specimen from the cumulative set of data can be seen here.
 
Figure 11: Premature ventricular complexes/contractions
4] Paced :
Provisional cardiac pace is the implementation of an artificial electrical stimulus to the heart in the expectation of generating depolarization of the cardiac cells. It is accomplished whenever the patient's own intrinsic or built-in capacity to pace or cause extra efficient depolarization loses. Pacemaker Rhythm is a common concept of the spread of cardiac depolarization by a transplanted electronic appliance.
 
Figure 12: Paced
5] Fusion of Ventricular and Normal
A fusion beat took place when electrical impulses from various sources operate on the same region of the heart at the very same time. When trying to act on ventricular chambers, it is called ventricular fusion beat, while atrial fusion beats are produced by exploding currents in atrial chambers. Ventricular fusion beats may arise when the natural rhythm of the heart and the pulse of the pacemaker correlate to initiate the same portion of the ventricle at the same time, causing visible variation in the layout and height of the QRS complex of the electrocardiogram reading of the functioning of the heart. The merging of ventricular and normal ECG samples from the cumulative set of data can be seen here.
 
Figure 13: Fusion of Ventricular and Normal

 
 
Figure 14: Comparison between Five Classes of Accuracy

 	Figure 14 shows the comparison between Five Classes of Accuracy which describes the lowest accuracy value is of V Class and maximum accuracy at S Class

 
Figure 15: Comparison between Five Classes of Precision

 	In Figure 15 comparison between Five Classes of Precision is noted and described. The lowest value of precision is of V class and maximum precision is of S Class.

 
Figure 16: Comparison between Five Classes of Specificity

In Figure 16 comparison between Five Classes of Specificity is noted and described. The lowest value of precision is of V class and maximum Specificity is of S Class.

 
Figure 17: Comparison between Five Classes of Sensitivity

 	In Figure 17 comparison between Five Classes of sensitivity is noted and described. The lowest value of precision is of N class and maximum sensitivity is of S Class.
 	In literature of a quantitative analysis of the synthetic ECG signals generated by our trained GANs, we consider several anecdotal examples and compare them to real ECG heartbeats taken from the training set.

 
Figure18: Comparison of Accuracy of Proposed and Traditional
 
Figure 19: Comparison of Precision of Proposed and Traditional

 
Figure 20: Comparison of Sensitivity of Proposed and Traditional

 
Figure 21: Comparison of Specificity of Proposed and Traditional

From all above figure (Figure 18-21) it is clear that proposed method outperform than the rest of the method.
Table 2: Comparison between several methods and proposed model
Methods	Accuracy	Precision	Specificity	Sensitivity
KPCA-ISVR	87.5378	59.2920	96.7143	79
DWT-ISVR	90.6000	64.6552	97.0714	82
GSNN	93.7422	96.5517	99.7857	92
GAN	97.4489	97.8022	99.8571	95

 
 	From table 2 shows the comparing performance of several methods with the proposed GAN method. It observed that specificity, sensitivity, precision, and accuracy of the classification of arrhythmia obtained by the suggested algorithm are better than the previous methods.

5. DISCUSSION :
 	Public source to ECG datasets had also led to the establishment of a variety of measures and frameworks for computer-aided ECG arrhythmia categorization in the last years, establishing constructive cross-disciplinary attempts that architects, mathematicians or non-linear concepts scientists are no strangers to. Almost every computer-aided ECG training algorithm comprises four major stages, such as the pre-processing of the Ecg waveform, the identification of the beats, the retrieval and evaluation of the features and, after this, the development of the classification algorithm. The pre-processing of the Ecg and the identification of the beats are outside the scope of this project, both studied extensively, and the identification of the rhythm is close to ideal results.
 	In this investigation, Proposed the DDGAN network  achieve the objective of the ECG signal classification. The ECG signal can be assigned to the DDGAN network and then a trained DDGAN network. We examine the performance of the DDGAN network using various state-of-the-art techniques. Performance evaluations of the proposed network were carried out using different parameters such as Accuracy, Precision, Specificity, and Sensitivity as shown in table 1.
 	 By analyzing and comparing the various criteria of the DDGAN network with KPCA-ISVR, DWT-ISVR, GSNN, It can be noticed that the proposed DDGAN network performs better classification results on the MIT-BIH data set than other techniques. It can be confirmed that the proposed DDGAN network attains an accuracy of 97.44 percent, a precision of 97.80 percent, a specificity of 99.85 percent and a sensitivity of 95 percent. The DDGAN network does not appear to be a massive comparative analysis with that of the GSNN in real dataset; even smaller enhancements in accuracy can have a major effect on public health. All ECG records in the MIT-BIH database are categorized into five main classes such as N-Normal, S-Supraventricular Ectopic Beats, V-Ventricular Ectopic Beats, F-Fusion of Ventricular and Normal, Q-Fusion of Paced and Normal etc. The type of arrhythmia can be detected based on specific ECG beats. [21]

6.CONCLUSION 
 	A unique GAN-based method for classifying electrocardiogram signals is suggested in this study. A efficient and versatile GAN is implemented.Today, the several ECG Identification Techniques implement new, contemporary machine learning algorithms. The article addresses that even a massive Deep Dense Generative Adversarial Network might correctly identify cardiac arrhythmias than doctors, due to major advances in the field of machine learning. In the present study, the problem of ECG arrhythmia classification is considered. A Deep Dense Generative Adversarial Network (GAN) architecture is proposed that can be trained to generate ECG signals which are similar to real ECG signals observed in the data. Also  Proposed DDGAN is able to classify 15 different arrhythmia. In the study, Proposed  DDGAN is compared KPCA-ISVR, DWT-ISVR, and GSNN. It is concluded by comparing it is explained that Proposed DDGAN method is better than these two methods with an overall 97.44% percent accuracy. This article attributes this enhancement to the amazing ability of a densely integrated GAN design to perceive the spatial pattern of the ECG signal. Technique for classifying the ECG signal and Demonstrated to be efficient on the MIT-BIH and Hospital dataset for recognition  Classes of arrhythmia

7.REFERENCES 
[1] ÖzalYildirim, A novel wavelet sequence based on deep bidirectional LSTM network model for ECG signal classification, Computers in Biology and Medicine, Volume 96, 2018, Pages 189-202.
[2] Rajpurkar, Pranav &Hannun, Awni&Haghpanahi, Masoumeh & Bourn, Codie & Y. Ng, Andrew. (2017). Cardiologist-Level Arrhythmia Detection with Convolutional Neural Networks.
[3] S. Kiranyaz, T. Ince, R. Hamila and M. Gabbouj, "Convolutional Neural Networks for patient-specific ECG classification," 2015 37th Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC), Milan, 2015, pp. 2608-2611, doi: 10.1109/EMBC.2015.7318926.
[4] M. Salem, S. Taheri and J. Yuan, "ECG Arrhythmia Classification Using Transfer Learning from 2- Dimensional Deep CNN Features," 2018 IEEE Biomedical Circuits and Systems Conference (BioCAS), Cleveland, OH, 2018, pp. 1-4, doi: 10.1109/BIOCAS.2018.8584808.
[5] S. Saadatnejad, M. Oveisi, M. Hashemi, ”LSTM-Based ECG Classification for Continuous Monitoring on Personal Wearable Devices”, IEEE Journal of Biomedical and Health Informatics (JBHI), 2019.
[6] Junli Gao, Hongpo Zhang, Peng Lu, Zongmin Wang, "An Effective LSTM Recurrent Network to Detect Arrhythmia on Imbalanced ECG Dataset", Journal of Healthcare Engineering, vol. 2019, Article ID 6320651, 10 pages, 2019. https://doi.org/10.1155/2019/6320651
[7] Golany, Tomer &Lavee, Gal &Yarden, Shai & Radinsky, Kira. (2020). Improving ECG Classification Using Generative Adversarial Networks. Proceedings of the AAAI Conference on Artificial Intelligence. 34. 13280-13285. 10.1609/aaai.v34i08.7037.
[8] Luz, E. J. d. S.; Schwartz, W. R.; Camara-Chavez, G.; and Menotti, D. 2016. ECG-based heartbeat classification for arrhythmia detection: A survey. Computer methods and programs in biomedicine 127:144–164.
[9] Kass, R., and Clancy, C. 2006. Basis and Treatment of Cardiac Arrhythmias. Handbook of Experimental Pharmacology. Springer Berlin Heidelberg.
[10] Ye, C., Kumar, B. V., & Coimbra, M. T. (2012) – “Heartbeat classification using morphological and dynamic features of ECG signals”. IEEE Transactions on Biomedical Engineering, 59(10), 2930-2941. 
[11] Chazal, P. & Reilly, R. (2007) – “A patient-adapting heartbeat classifier using ECG morphology and heartbeat interval features”. 53:2535-43.
[12] Escalona-Morán, M. A., Soriano, M. C., Fischer, I., &Mirasso, C. R. (2014) “Electrocardiogram classification using reservoir computing with logistic regression”. IEEE Journal of Biomedical and health Informatics, 19(3), 892-898.
[13] Al Rahhal, M. M., Bazi, Y., AlHichri, H., Alajlan, N., Melgani, F., &Yager, R. R. (2016) – “Deep learning approach for active classification of electrocardiogram signals”. Information Sciences, 345, 340-354.
[14] Kiranyaz, S., Ince, T., &Gabbouj, M. (2015) “Real-time patient-specific ECG classification by 1-D convolutional neural networks”. IEEE Transactions on Biomedical Engineering, 63(3), 664-675.
[15] Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S. &Bengio, Y. (2014), “Generative adversarial nets”. In Advances in neural information processing systems, pp. 2672-2680
[16] MaedehKianiSarkalehm, AsadollahShahbahrami, Classification of ECG Arrhythmias using Discrete Wavelet Transform and Neural Networks, International Journal of Computer Science, Engineering and Applications (IJCSEA), Vol.2, No.1, February 2012.
[17] https://en.wikipedia.org/wiki/Electrocardiography 
[18] www.kiraradinsky.com [19] Milad Salem, Shayan Taheri, Jiann-Shiun Yuan. "ECG Arrhythmia Classification Using Transfer Learning from 2- Dimensional Deep CNN Features" , 2018 IEEE Biomedical Circuits and Systems Conference (BioCAS), 2018
[20] KhadoudjaGhanem. "An Experimental Investigation of Wavelets for ECG Signal Denoising”, Proceedings of the International Conference on Engineering & MIS 2015 - ICEMIS '15, 2015
[21] [https://www.physionet.org/physiobank/database/mitdb/ "PhysioBank," vol. 2004: Physionet.]

