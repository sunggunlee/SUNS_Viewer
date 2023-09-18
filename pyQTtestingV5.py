from PyQt5.QtWidgets import *
from PyQt5.QtCore import Qt, pyqtSignal, QT_VERSION_STR

# importing system
import sys
import os.path
import settings 

settings.myList['base_path'] = os.getcwd()
sys.path.append('C:/Users/sungg/Shallow-UNet-Neuron-Segmentation_SUNS')

#from suns.run_suns import suns_batch
import multiprocessing as mp

#from suns.PreProcessing.preprocessing_functions import preprocess_video
#from demo.train_1_test_3.demo_train_CNN_params_1to3 import *
import demo
#import os.path

import numpy as np
import h5py
import mat73
from scipy.ndimage.morphology import binary_erosion
import scipy.io
from scipy.io import savemat, loadmat
import cv2
import random

# importing pyqtgraph as pg
import pyqtgraph as pg
from PyQt5.QtGui import *
from PyQt5.QtCore import *
#import pyqtgraph.ptime as ptime
cwd = os.getcwd()
#print("Current working directory is", cwd)

# Image View class
class ImageView(pg.ImageView):
 
    # constructor which inherit original
    # ImageView
    def __init__(self, *args, **kwargs):
        pg.ImageView.__init__(self, *args, **kwargs)

class SelectDelegate(QStyledItemDelegate):
    def initStyleOption(self, opt, index):
        super().initStyleOption(opt, index)
        if self.parent().currentIndex() == index.row():
            opt.backgroundBrush = QBrush(Qt.yellow)
            #print(self.parent().currentIndex())



#Main Class (Opens first)   
class VideoPlayer(QMainWindow):
    frameChanged = pyqtSignal([], [int])
    """
    def __init__(self):
        super().__init__()  #initializes everything that the Qwidget object
                                #initializes before adding your own initialization 
    
    def __init__(self,parent):
        super(VideoPlayer, self).__init__(parent) 
    """
    def __init__(self):
        super().__init__()
        #self.setMouseTracking(True)
        #General Information 
        
       # setting title
        self.setWindowTitle("SUNS GUI")
 
        # setting geometry,moves the initial pop-up around x,y,width height?

        #self.setGeometry(100, 100, 1700, 600)       
        self.setGeometry(500, 500, 1700, 600)   
   
#%% Widgets
        # creating a widget object
        widget = QWidget()
        
        # creating a label
        Menulabel = QLabel("Side Menu")
        
        self.combobox = QComboBox()
        #self.combobox.addItems([settings.myVideos['v1Name'], settings.myVideos['v2Name'],
        #                        settings.myVideos['v3Name'], settings.myVideos['v4Name']])
        self.combobox.activated.connect(lambda: self.load_data("switch"))
        self.model = self.combobox.model()
        self.combobox.setItemDelegate(
            SelectDelegate(self.combobox))

        #Raw Video Label
        self.rawVidLabel = QLabel("Raw Video")
        self.preVidLabel = QLabel("Pre-Processed Video")
        #Play/Pause Button
        self.playButton = QPushButton()
        self.playButton.setEnabled(True)
        self.playButton.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.playButton.clicked.connect(self.play)

        self.training = QPushButton("Training")
        self.training.setEnabled(True)
        self.training.clicked.connect(self.open_training)

        self.uploadTestVid = QPushButton("Upload Video")
        self.uploadTestVid.setEnabled(True)
        self.uploadTestVid.clicked.connect(lambda: self.load_data("load"))

        #Play/Pause Button
        self.preProcess = QPushButton('Pre-Process Video')
        self.preProcess.setEnabled(False)
        #self.preProcess.clicked.connect(self.pre_process)
        self.preProcess.clicked.connect(self.open_pre_process)


        self.cellSeg = QPushButton('Cell Segmentation')
        self.cellSeg.setEnabled(False)
        self.cellSeg.clicked.connect(self.open_cell_seg)

        self.tempunmix = QPushButton('Temporal Unmixing')
        self.tempunmix.setEnabled(True)
        self.tempunmix.clicked.connect(self.open_temp_unmix)
        self.tempunmix.setEnabled(False)

        self.loadMask = QPushButton("Load Masks")
        self.loadMask.setEnabled(True)
        self.loadMask.clicked.connect(self.loadMaskFunc)
        #self.cellSeg.clicked.connect(self.test)

        #Frame Label
        self.currentFrameLabel = QLabel()

        #self.loadMaskLabel = QLabel()
        #self.loadMaskLabel.setMaximumWidth(300)

        #Check Box for GT Masks
        self.checkbox = QCheckBox("GT Masks All-On")
        self.checkbox.setTristate(False)
        self.checkbox.setEnabled(False)
        self.checkbox.stateChanged.connect(self.GTallon)

        self.checkbox_temp = QCheckBox("GT Masks Temp-On")
        self.checkbox_temp.setTristate(False)
        self.checkbox_temp.setEnabled(False)
        self.checkbox_temp.stateChanged.connect(self.GTtempon)

        self.checkbox_trace = QCheckBox("Trace Neurons Only")
        self.checkbox_trace.setTristate(False)
        self.checkbox_trace.setEnabled(False)
        self.checkbox_trace.stateChanged.connect(self.GTtraceOn)

        self.SNRminmax = QLineEdit(placeholderText = "SNR Min, SNR Max")
        self.SNRminmax.setMaximumWidth(240)
        self.SNRminmax.returnPressed.connect(self.setSNR)

        #self.SNRmax.returnPressed.connect(self.setSNRmax)


        #Slider and arrow buttons for frame traversal
        self.frameSlider = QSlider(Qt.Horizontal)
        
        #self.frameSlider.setMinimumWidth(1000)

        self.prevFrameButton = QPushButton("<")
        self.prevFrameButton.setMaximumWidth(100)
        self.nextFrameButton = QPushButton(">")
        self.nextFrameButton.setMaximumWidth(100)

        self.prevFrameButton.clicked.connect(self.prevFrame)
        self.nextFrameButton.clicked.connect(self.nextFrame)
        self.frameSlider.valueChanged.connect(self.showFrame)
        self.frameSlider.setTickPosition(QSlider.TicksBelow)
        self.frameSlider.setTickInterval(100)
        


        # setting configuration options
        pg.setConfigOptions(antialias = True)

       
        #self.load_data()
        """
        hf_in = h5py.File('C:/Users/sungg/Downloads/Gong 2023 Summer/SUNS_paper_reproduction-main/SUNS_paper_reproduction-main/demo/data/YST_part11.h5', 'r')
        keys1 = list(hf_in.keys())
        data = np.array(hf_in[keys1[0]][:]) 
        self.data = data
        print("First Window:", self.data.shape)
        """
        """
        #hf_in2 = h5py.File('C:/Users/sungg/Downloads/YST_part11.h5', 'r')
        hf_in2 = h5py.File('C:/Users/sungg/Shallow-UNet-Neuron-Segmentation_SUNS/demo/data/noSF 1to3/network_input/YST_part11.h5', 'r')
        keys2 = list(hf_in2.keys())
        data2 = np.array(hf_in2[keys2[0]][:]) 
        self.data2 = data2
        print("Second Window:", self.data2.shape)
        """
        
        
        # creating a graphics layout widget
        win = pg.GraphicsLayoutWidget()
        win2 = pg.GraphicsLayoutWidget()
        
        # adding view box object to graphic window
        self.view = win.addViewBox()
        self.view2 = win2.addViewBox()

        self.view.setBackgroundColor('w')
        self.view2.setBackgroundColor('w')

        ##lock the aspect ratio so pixels are always square
        self.view.setAspectLocked(True)
        self.view2.setAspectLocked(True)
 
        # Create image item
        self.img = pg.ImageItem(border='w')
        self.img2 = pg.ImageItem(border = 'w')
        self.img3 = pg.ImageItem(border='w')
        self.img4 = pg.ImageItem(border ='w')
        self.img5 = pg.ImageItem(border = 'w')

        self.img.mousePressEvent = self.getPos
        #self.img.MouseButtonPress = self.getPos

        #self.img3.setCompositionMode(QPainter.CompositionMode.CompositionMode_Overlay)
        #self.img3.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        #self.img3.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

        #self.img4.setColorMap('magma')
        #print(self.img3.getColorMap())

        # adding image item to the view box
        self.view.addItem(self.img)
        self.view2.addItem(self.img2)
        self.view.addItem(self.img3)
        self.view2.addItem(self.img4)
        self.view2.addItem(self.img5)
       
       
        #self.img.setColorMap('magma')
        # Set initial view bounds
        #view.setRange(QRect(QPoint(0, 0), QSize(data.shape[1], data.shape[2])))
        #view2.setRange(QRect(QPoint(0, 0), QSize(data2.shape[1], data2.shape[2])))

        self.view.setRange(QRect(QPoint(0, 0), QSize(120, 88)))
        self.view2.setRange(QRect(QPoint(0, 0), QSize(120, 88)))

        # left, top, width and height integer

        # helps in incrementing
        self.i = 0
        if self.i == 0: 
            self.on = False
            self.GTon = False
            self.TempOn = False
            self.preOn = False
            self.TraceOn = False
            self.FirstClick = True   #First click for neuron selection 
            self.Traces = False   #Traces generated (not generated from initialization of GUI)

        # getting time
        #self.updateTime = ptime.time()
        # fps
        #self.fps = 0
        

        #%% Layout 
        self.layout = QGridLayout()
        self.sublayout1 = QVBoxLayout() #Toolbar layout
        self.sublayout2 = QHBoxLayout()
        self.sublayout3 = QVBoxLayout() #Video processing layout

        # minimum width value of the label
        
 
        # setting this layout to the widget
        widget.setLayout(self.layout)
        
        self.layout.addLayout(self.sublayout3, 1,0)
        self.sublayout3.addWidget(self.combobox)
        self.sublayout3.addWidget(self.training)
        self.sublayout3.addWidget(self.uploadTestVid)
        self.sublayout3.addWidget(self.preProcess)
        self.sublayout3.addWidget(self.cellSeg)
        self.sublayout3.addWidget(self.loadMask)
        self.sublayout3.addWidget(self.tempunmix)
        self.sublayout3.addStretch()  #Aligns them to the top


        self.layout.addLayout(self.sublayout1, 2,0)
        self.sublayout1.addWidget(self.checkbox)
        self.sublayout1.addWidget(self.checkbox_temp)
        self.sublayout1.addWidget(self.checkbox_trace)
        self.sublayout1.addWidget(self.SNRminmax, alignment=(Qt.AlignmentFlag.AlignCenter))


        self.layout.addLayout(self.sublayout2, 4,1,1,2)
        #self.sublayout2.addWidget(self.prevFrameButton)
        self.sublayout2.addWidget(self.frameSlider)
        #self.sublayout2.addWidget(self.nextFrameButton)


        # adding label in the layout
        #self.layout.addWidget(Menulabel, 0, 0, alignment=Qt.AlignmentFlag.AlignCenter)
        # plot window goes on right side, spanning 3 rows
        #self.layout.setColumnStretch(4,1,)
        self.layout.addWidget(win, 0, 1, 3, 1)
        self.layout.addWidget(win2, 0,2,3,1)
        self.layout.addWidget(self.currentFrameLabel, 0,0,1,1, alignment=(Qt.AlignmentFlag.AlignCenter and Qt.AlignmentFlag.AlignTop))
        #self.layout.addWidget(self.checkbox, 1,0,1,1)
        #self.layout.addWidget(self.preProcess, 3,0,1,1)
        self.layout.addWidget(self.rawVidLabel,3,1, alignment=Qt.AlignmentFlag.AlignCenter)
        self.layout.addWidget(self.playButton, 4,0,1,1)
        """
        self.layout.addWidget(self.prevFrameButton, 3,0, alignment=Qt.AlignmentFlag.AlignLeft)
        self.layout.addWidget(self.frameSlider,4,1,1,2)
        self.layout.addWidget(self.nextFrameButton, 3,0, alignment=Qt.AlignmentFlag.AlignRight)
        """
        # setting this widget as central widget of the main window
        self.setCentralWidget(widget)

        #Status of Player

        # showing all the widgets
        self.show()
        print("Free GPU Memory:", get_gpu_memory(), " MB")

        
#%% Functions
    def load_data(self, action):
        if (action == 'load'):   #loading new test video
            self.test_fileName, dummy = QFileDialog.getOpenFileName(self, "Open input file")
            print("Test File Name:", self.test_fileName)
            file_path_components = self.test_fileName.split('/')
            testVideo = file_path_components[-1].rsplit('.', 1)
            testVideo = testVideo[0]
            print("TestVideo:", testVideo)
            print("Index:", settings.myList['cindex'])


            #Add the test video to combobox
            self.combobox.addItem(testVideo + " (T)")

            if self.test_fileName.endswith(".h5"):
                print("This is an h5 file and will be converted to a numpy array")
                hf_in = h5py.File(self.test_fileName, 'r')
                keys1 = list(hf_in.keys())
                data = hf_in[keys1[0]]
                self.data = data
                print("First Window:", self.data.shape)
                
                self.file_path_components = self.test_fileName.split('/')
                self.inputVideo = self.file_path_components[-1].rsplit('.', 1)  #Obtain actual file name
                #Add to Global Variables List
                
                #video_name variable reserved for the test video 
                settings.myList['video_name'] = self.inputVideo[0]
                #Once test video has been loaded, the pre-processing video is operable
                self.preProcess.setEnabled(True)

                self.img.setImage(self.data[self.i])
            


        if (action == 'switch'):  #switching between test videos 
            settings.myList['cindex'] = self.combobox.currentIndex()  #zero indexed
            AllItems = [self.combobox.itemText(i) for i in range(self.combobox.count())]
            print("ComboBox entries:", AllItems)
            print("Current Entry:", self.combobox.itemText(settings.myList['cindex']))
            """
            try:
                fileName = settings.myVideos['v{}Loc'.format(settings.myList['cindex'])]
                self.fileName = str(fileName)
            except TypeError:
                fileName = self.test_fileName
            """
            movieName = str(self.combobox.itemText(settings.myList['cindex'])+'.h5') 
            print('movieName:', movieName)
            print("testVideo:", settings.myList['video_name'])
            
            for key, value in settings.myVideos.items():
                if key.startswith('v') and key.endswith('Loc') and value.endswith('{}'.format(movieName)):
                    self.fileName = str(value)
            
            #FileName is defined as the test video
            if movieName == settings.myList['video_name']+' (T).h5': #(T) indicating test video
                print("This is the test video")
                self.fileName = self.test_fileName

            # fileName is the path for the video that is displayed 
            if self.fileName.endswith(".h5"):
                print("This is an h5 file and will be converted to a numpy array")
                hf_in = h5py.File(self.fileName, 'r')
                keys1 = list(hf_in.keys())
                data = hf_in[keys1[0]]
                self.data = data
                print("First Window:", self.data.shape)
                print(self.fileName)
                self.file_path_components = self.fileName.split('/')
                self.inputVideo = self.file_path_components[-1].rsplit('.', 1)  #Obtain actual file name
                #Add to Global Variables List
                
                #settings.myList['video_name'] = self.inputVideo[0]

                self.img.setImage(self.data[self.i])
                #self.playButton.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
            

            #Need to show the first frame
            #if len(fileName) and os.path.isfile(fileName):
                #self.showFrame(0)

          
    # method to update the data of image
    def updateData(self):
        ## Display the data
        """
        if self.i == 0: 
            self.on = False
            self.playButton.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        """
        if self.on == True:
            self.img.setImage(self.data[self.i])

        """if self.PosOn == True: 
            self.img.clear()
            print("Shape:", self.PosView)
            self.img.setImage(self.PosView)
            print("This is being displayed")"""

        if self.preOn == True and self.GTon == False and self.TempOn == False: 
            #self.img4.setImage(self.data2[self.i])
            #self.img2.setOpacity(0.2)
            self.img2.clear()
            self.img2.setImage(self.data2[self.i])
            
        #if self.GTon == True and settings.myList['GTpred'] == True:
        if self.GTon == True and self.TempOn == False: 
            self.img.clear()
            self.img.setImage(self.rawGTall[self.i])
            if self.preOn == True: 
                self.img2.clear()
                #self.img2.setImage(self.preGTall[self.i])
                self.img2.setImage(self.preGTall[self.i])

        if self.TempOn == True and self.GTon == True: 
            self.img.clear()
            self.img.setImage(self.rawGTboth[self.i])
            if self.preOn == True: 
                self.img2.clear()
                self.img2.setImage(self.preGTboth[self.i])
            

        if self.TempOn == True and self.GTon == False: 
            self.img.clear()
            self.img.setImage(self.rawGTtempOnly[self.i])
            if self.preOn == True:
                self.img2.clear()
                self.img2.setImage(self.preGTtempOnly[self.i])
        
        if self.TraceOn == True:
            self.img.clear()
            self.img.setImage(self.rawTraceAll[self.i])

        

        # creating new value of i
        try:
            self.i = (self.i + 1) % min(self.data.shape[0], self.data2.shape[0])
        except AttributeError:
            self.i = (self.i + 1) % self.data.shape[0]
        
    
        # creating a qtimer
        if self.on == False: 
            return False
        
        
        QTimer.singleShot(20, self.updateData) #milliseconds change for fps 

        #print(self.i)
        # getting current time
        #now = ptime.time()
        # temporary fps
        #fps2 = 1 / (now - self.updateTime)
        # updating the time
        #self.updateTime = now
        # setting original fps value
        #self.fps = self.fps * 0.9 + fps2 * 0.1
        #print(self.fps)   
        #print("Current Frame:", self.i) #Keep track of the frame
        #self.currentFrameLabel.setText("Frame: "+ str(self.i+1) + "/" + str(self.data.shape[0]))
        #self.showFrame()

        self.currentFrameLabel.setText("Frame: "+ str(self.i+1) + "/" + str(self.data.shape[0]))
        self.showFrame()

             
    def play(self):
        print("Pressed")
        #print("Min,max", self.img2.quickMinMax())
        print("self.preOn:", self.preOn)
        print("self.GTon:", self.GTon)
        print("Self.Tempon:", self.TempOn)
        #print("Self.PosOn:", self.PosOn)

        #print("Min,max", self.img2.quickMinMax())

        if self.on == False:
            self.on = True
            #self.PosOn = False #turn off the pause screen for selecting neurons
            self.playButton.setIcon(self.style().standardIcon(QStyle.SP_MediaPause))
        elif self.on == True:
            self.on = False
            self.playButton.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
       
        

        self.updateData()
        print("self.On:", self.on)
    
    



    def getPos(self , event):
        self.y = int(event.pos().x())
        #self.y = abs(int(event.pos().y()) - self.data.shape[2]+1) #since matplot and pyqt flipped 
        self.x = abs(int(event.pos().y())) #since matplot and pyqt flipped 

        #Pause the Video
        self.on = False
        self.playButton.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        print("X:", self.x, " Y:", self.y)

        #self.PosOn = True

        #Setting screen to the "positional screen"
        # ------------------------------------------------------------
        """
        red = self.data[self.i,:,:].copy()
        green = self.data[self.i,:,:].copy()
        blue = self.data[self.i,:,:].copy()

        for neuron in self.neuron_colors.keys():
            # 0--> R, 1 --> G, 2--> B, 3 --> rows, 4--> cols
            red[self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][0]
            green[self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][1]
            blue[self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][2]

        #a = np.array([red[:,:,0], green[:,:,0], blue[:,:,0]]).transpose(1,2,0)

        
        #for frame in range(0, self.data.shape[0]):
        self.PosView = np.array([red[:,:], green[:,:], blue[:,:]]).transpose(1,2,0)
        
        self.img.clear()
        print("New image being displayed")
        self.img.setImage(self.PosView)
        """

        if self.FirstClick == True: 
            self.PosRed = self.data[self.i,:,:].copy()
            self.PosGreen = self.data[self.i,:,:].copy()
            self.PosBlue = self.data[self.i,:,:].copy()

            for neuron in self.neuron_colors.keys():
                # 0--> R, 1 --> G, 2--> B, 3 --> rows, 4--> cols
                self.PosRed[self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][0]
                self.PosGreen[self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][1]
                self.PosBlue[self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][2]
        # ------------------------------------------------------------
        for neuron in range(0, self.neuron_rows.shape[0]):
            row = self.neuron_rows[neuron]
            col = self.neuron_cols[neuron]
            if self.x in row and self.y in col:
                row_loc = np.where(row==self.x)
                col_loc = np.where(col==self.y)
                print(row)
                print(col)
                print(row_loc)
                print(col_loc)
                neuron_loc = np.intersect1d(row_loc, col_loc)
                if neuron_loc.size:
                    self.FirstClick = False 
                    print("Neuron:", neuron)

                    #Add neuron to selected neurons list

                    #Removing previously added neuron
                    if neuron in self.selected_neurons: 
                        self.selected_neurons.remove(neuron)
                        print("Getting rid of neuron")
                        name = 'n{}'.format(neuron) #Dictionary names

                        self.PosRed[self.neuron_colors[name][4],self.neuron_colors[name][3]] = self.neuron_colors[name][0]
                        self.PosGreen[self.neuron_colors[name][4],self.neuron_colors[name][3]] = self.neuron_colors[name][1]
                        self.PosBlue[self.neuron_colors[name][4],self.neuron_colors[name][3]] = self.neuron_colors[name][2]

                        self.PosView = np.array([self.PosRed[:,:], self.PosGreen[:,:], self.PosBlue[:,:]]).transpose(1,2,0)
                        self.img.clear()
                        print("Colors Changed")
                        self.img.setImage(self.PosView)

                        self.graphWidget.removeItem(self.plotItems[neuron])
                        #Adjust the offset since a trace is being removed
                        self.offset -= self.unmixed_traces[:,neuron].max() - 150

                    #Adding New Neuron 
                    elif neuron not in self.selected_neurons:
                        self.selected_neurons.add(neuron)  #set

                        name = 'n{}'.format(neuron) #Dictionary names

                        #Change color of neuron to white
                        self.PosRed[self.neuron_colors[name][4],self.neuron_colors[name][3]] = 255
                        self.PosGreen[self.neuron_colors[name][4],self.neuron_colors[name][3]] = 255
                        self.PosBlue[self.neuron_colors[name][4],self.neuron_colors[name][3]] = 255
                        
                        #Display new image
                        self.PosView = np.array([self.PosRed[:,:], self.PosGreen[:,:], self.PosBlue[:,:]]).transpose(1,2,0)
                        self.img.clear()
                        print("New image being displayed")
                        self.img.setImage(self.PosView)
                        if self.Traces == True: 
                            n = self.unmixed_traces[:, neuron]

                            if self.first_run == True: 
                                self.offset = 0
                            if self.first_run == False: 
                                self.offset = self.offset + self.prevMax + 150
                            
                            self.prevMax = n.max()
                            n = n + self.offset
                            neuron_name = 'n{}'.format(neuron)
                            pen = pg.mkPen(color=(self.neuron_colors[neuron_name][0], self.neuron_colors[neuron_name][1], self.neuron_colors[neuron_name][2]))

                            a = self.graphWidget.plot(self.num, n, pen=pen)
                            self.plotItems[neuron] = a
                            self.first_run = False

                            self.graphWidget.setFixedHeight(len(self.selected_neurons) * 150)

                            


    def GTallon(self):
        print("GT Masks Always On")
        
        print("Self.data shape is:", self.data.shape)

        if self.GTon == False:
            self.GTon = True
        else: 
            self.GTon = False
            print("All On masks turned off")
            self.data2 = settings.myData['preprocess_data'].copy()
            #self.img.clear()
        
        if settings.myList['GTpred'] == False: 
            GTallon_error = QMessageBox()
            GTallon_error.setWindowTitle("SUNS GUI")
            GTallon_error.setText("GT mask predictions have not been generated yet. Please go to Cell Segmentation")
            GTallon_error.setIcon(QMessageBox.Critical)
            x = GTallon_error.exec_()


        #Converting video data to uint8 for RGB conversion
        for frame in range(0,self.data.shape[0]):
            self.data[frame,:,:] = (self.data[frame,:,:]/self.data[frame,:,:].max() * 255).astype(np.uint8)  
        red = self.data.copy()
        green = self.data.copy()
        blue = self.data.copy()

        for neuron in self.neuron_colors.keys():
            # 0--> R, 1 --> G, 2--> B, 3 --> rows, 4--> cols
            red[:,self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][0]
            green[:,self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][1]
            blue[:,self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][2]

        #a = np.array([red[:,:,0], green[:,:,0], blue[:,:,0]]).transpose(1,2,0)

        self.rawGTall = []
        
        for frame in range(0, self.data.shape[0]):
            nextFrame = np.array([red[frame,:,:], green[frame,:,:], blue[frame,:,:]]).transpose(1,2,0)
            self.rawGTall.append(nextFrame)
        
        self.rawGTall = np.array(self.rawGTall)
        print("Shape of raw all is:", self.rawGTall.shape)

        try: 
            """
            self.preprocess_data = settings.myData['preprocess_data'].copy()
            self.preprocess_data = np.array(self.preprocess_data)
            print("Preprocess data shape:", self.preprocess_data.shape)
            print("Preprocess data max, min", self.preprocess_data[0,:,:].max(), self.preprocess_data[0,:,:].min())
            print("Raw data max, min", self.data[0,:,:].max(), self.data[0,:,:].min())
            print("data:", self.data[0,:,:])
            """
            
            preprocess_data = self.data2.copy()

            for frame in range(0,preprocess_data.shape[0]):
                preprocess_data[frame,:,:] = (preprocess_data[frame,:,:]/preprocess_data[frame,:,:].max() * 255).astype(np.uint8)  
            print("Preprocess data max, min", preprocess_data[0,:,:].max(), preprocess_data[0,:,:].min())

            """            #------------------
            self.preGTall = []
            for frame in range(0, preprocess_data.shape[0]):
                self.preGTall.append(preprocess_data[frame,:,:])
            
            self.preGTall = np.array(self.preGTall)

            """
            
            red = preprocess_data.copy()
            green = preprocess_data.copy()
            blue = preprocess_data.copy()

            for neuron in self.neuron_colors.keys():
                # 0--> R, 1 --> G, 2--> B, 3 --> rows, 4--> cols
                red[:,self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][0]
                green[:,self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][1]
                blue[:,self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][2]
            
            self.preGTall = []

            for frame in range(0, preprocess_data.shape[0]):
                nextFrame = np.array([red[frame,:,:], green[frame,:,:], blue[frame,:,:]]).transpose(1,2,0)
                self.preGTall.append(nextFrame)
            
            self.preGTall = np.array(self.preGTall)
            print("Shape of pre all is:", self.preGTall.shape)

        except AttributeError:
            print("Preprocess video has not been generated yet. The masks will only be displayed on the raw video")
                  
        print(self.GTon)



    def GTtempon(self):   
        print("GT Masks Temporarily On")
        if self.TempOn == False: 
            #--------------------------------- Both temp and all on masks ----------------------# 

            #Converting video data to uint8 for RGB conversion
            for frame in range(0,self.data.shape[0]):
                self.data[frame,:,:] = (self.data[frame,:,:]/self.data[frame,:,:].max() * 255).astype(np.uint8)  
            red = self.data.copy()
            green = self.data.copy()
            blue = self.data.copy()

            for neuron in self.neuron_colors.keys():
                # 0--> R, 1 --> G, 2--> B, 3 --> rows, 4--> cols
                red[:,self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][0]
                green[:,self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][1]
                blue[:,self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][2]
                for frame in self.neuron_colors[neuron][5]:
                    red[frame, self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = 255
                    green[frame, self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = 255
                    blue[frame, self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = 255

            self.rawGTboth = []

            for frame in range(0, self.data.shape[0]):
                nextFrame = np.array([red[frame,:,:], green[frame,:,:], blue[frame,:,:]]).transpose(1,2,0)
                self.rawGTboth.append(nextFrame)
            
            self.rawGTboth = np.array(self.rawGTboth)
            print("Shape of raw temp both is:", self.rawGTboth.shape)
            
            #--------------------------------- Temp Mask Only -----------------------------# 
            self.rawGTtempOnly = []

            red_temp = self.data.copy()
            green_temp = self.data.copy()
            blue_temp = self.data.copy()

            for neuron in self.neuron_colors.keys():
            # 0--> R, 1 --> G, 2--> B, 3 --> rows, 4--> cols, 5 --> active times
                for frame in self.neuron_colors[neuron][5]:
                    red_temp[frame, self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][0]
                    green_temp[frame, self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][1]
                    blue_temp[frame, self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][2]
            for frame in range(0, self.data.shape[0]):
                nextFrame = np.array([red_temp[frame,:,:], green_temp[frame,:,:], blue_temp[frame,:,:]]).transpose(1,2,0)
                self.rawGTtempOnly.append(nextFrame)
            
            self.rawGTtempOnly = np.array(self.rawGTtempOnly)
            self.TempOn = True

            # For pre-processing video 
            try: 
            #--------------------------------- Both temp and all on masks ----------------------# 

                preprocess_data = self.data2.copy()

                for frame in range(0,preprocess_data.shape[0]):
                    preprocess_data[frame,:,:] = (preprocess_data[frame,:,:]/preprocess_data[frame,:,:].max() * 255).astype(np.uint8)  
                print("Preprocess data max, min", preprocess_data[0,:,:].max(), preprocess_data[0,:,:].min())
                
                red = preprocess_data.copy()
                green = preprocess_data.copy()
                blue = preprocess_data.copy()

                for neuron in self.neuron_colors.keys():
                    # 0--> R, 1 --> G, 2--> B, 3 --> rows, 4--> cols
                    red[:,self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][0]
                    green[:,self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][1]
                    blue[:,self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][2]
                    for frame in self.neuron_colors[neuron][5]:
                        red[frame, self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = 255
                        green[frame, self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = 255
                        blue[frame, self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = 255
                self.preGTboth = []

                for frame in range(0, preprocess_data.shape[0]):
                    nextFrame = np.array([red[frame,:,:], green[frame,:,:], blue[frame,:,:]]).transpose(1,2,0)
                    self.preGTboth.append(nextFrame)
                
                self.preGTboth = np.array(self.preGTboth)
                print("Shape of pre all is:", self.preGTboth.shape)

            #--------------------------------- Temp Mask Only -----------------------------# 

                self.preGTtempOnly = []
                red_preTemp = preprocess_data.copy()
                green_preTemp = preprocess_data.copy()
                blue_preTemp = preprocess_data.copy()

                for neuron in self.neuron_colors.keys():
                # 0--> R, 1 --> G, 2--> B, 3 --> rows, 4--> cols, 5 --> active times
                    for frame in self.neuron_colors[neuron][5]:
                        red_preTemp[frame, self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][0]
                        green_preTemp[frame, self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][1]
                        blue_preTemp[frame, self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][2]
                for frame in range(0, preprocess_data.shape[0]):
                    nextFrame = np.array([red_preTemp[frame,:,:], green_preTemp[frame,:,:], blue_preTemp[frame,:,:]]).transpose(1,2,0)
                    self.preGTtempOnly.append(nextFrame)
                
                self.preGTtempOnly = np.array(self.preGTtempOnly)

            except AttributeError:
                print("Preprocess video has not been generated yet. The masks will only be displayed on the raw video")

            
        else: 
            self.TempOn = False
            #self.img4.clear()
        #print("Shape:", self.tempOnVid.shape)

        print(self.TempOn)

    def GTtraceOn(self):
        
        print("Only trace neurons are being displayed")
        if self.TraceOn == False: 
            self.checkbox.setEnabled(False)
            self.checkbox_temp.setEnabled(False)

            for frame in range(0,self.data.shape[0]):
                self.data[frame,:,:] = (self.data[frame,:,:]/self.data[frame,:,:].max() * 255).astype(np.uint8)  
            red = self.data.copy()
            green = self.data.copy()
            blue = self.data.copy()
            
            for num in range(0,3):
                neuron = 'n{}'.format(num)
                # 0--> R, 1 --> G, 2--> B, 3 --> rows, 4--> cols
                red[:,self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][0]
                green[:,self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][1]
                blue[:,self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = self.neuron_colors[neuron][2]
                for frame in self.neuron_colors[neuron][5]:
                    red[frame, self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = 255
                    green[frame, self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = 255
                    blue[frame, self.neuron_colors[neuron][4],self.neuron_colors[neuron][3]] = 255

            self.rawTraceAll = []

            for frame in range(0, self.data.shape[0]):
                nextFrame = np.array([red[frame,:,:], green[frame,:,:], blue[frame,:,:]]).transpose(1,2,0)
                self.rawTraceAll.append(nextFrame)
            
            self.rawTraceAll = np.array(self.rawTraceAll)
            print("Shape of raw temp both is:", self.rawTraceAll.shape)

            self.TraceOn = True

        else: 
            self.TraceOn = False
            self.checkbox.setEnabled(True)
            self.checkbox_temp.setEnabled(True)
            self.img.clear()
            self.img.setImage(self.data[self.i])
        

    def pre_process(self):
        print("Pre-Processed Pressed")
        print('Video_Name:', settings.myList['video_name'])
        #self.preProcessQ.setGeometry(QRect(100, 100, 400, 200))
        #self.preProcessQ.show()
        if self.preOn == False: 
            self.preOn = True
            self.i = 0 #Resets to 0 but doesnt have to
            
            print("The video being pre-processed is: ", settings.myList['video_name'])

            os.chdir('C:/Users/sungg/Shallow-UNet-Neuron-Segmentation_SUNS/demo/train_3_test_1')
            #WILL NEED TO EDIT THIS IN THE FUTURE
            with open("C:/Users/sungg/Shallow-UNet-Neuron-Segmentation_SUNS/demo/train_3_test_1/demo_train_CNN_params_GUI.py") as d:
                exec(d.read())
            
            #Load data from global variable
            #self.data2 = settings.myData[0]
            
            self.data2 = settings.myData['preprocess_data']
            self.layout.addWidget(self.preVidLabel,3,2,alignment=Qt.AlignmentFlag.AlignCenter)
            self.img2.setImage(self.data2[self.i])
            

            self.updateData()
            

        else:
            print("Removing")
            self.preOn = False
            self.img2.clear()
            self.layout.removeWidget(self.preVidLabel)  #Not working not sure

            self.updateData()
        
        os.chdir(cwd)   #Change current directory back 
        #IMPORT SUNS AND DO PREPROCESSING
        #For now import a new video 
        """
        self.upload_data()
        print("Pre-Process Pressed")
        path = os.path.abspath('demo') #directory of the SUNS demo folder
        curr_dir = os.getcwd()
        os.chdir(path)
        import 

        os.chdir(curr_dir) #return to the original directory
    """
    
    def prevFrame(self):
        self.on = True
        self.play()
        self.i -= 1
        self.img.setImage(self.data[self.i])
        if self.preOn == True:
            self.img2.setImage(self.data2[self.i])
        self.currentFrameLabel.setText("Frame: "+ str(self.i) + "/" + str(self.data2.shape[0]))
        self.showFrame()
    
    def nextFrame(self):
        self.on = True
        self.play()
        self.i += 1
        self.img.setImage(self.data[self.i])
        if self.preOn == True:
            self.img2.setImage(self.data2[self.i])
        self.currentFrameLabel.setText("Frame: "+ str(self.i) + "/" + str(self.data2.shape[0]))
        self.showFrame()

    def showFrame(self):
        #print("Moved")
        self.frameSlider.setRange(0,self.data.shape[0])
        self.frameSlider.setValue(self.i)
        self.frameSlider.show()
        self.frameChanged.emit()
        self.frameChanged[int].emit(self.i)

    def setSNR(self):   #Sets the min and max SNR value for each pixel 
        self.SNRvalues = self.SNRminmax.text()
        print(self.SNRvalues)
        print(settings.myData['preprocess_data'].shape)
        try:
            SNRvals = [int(x) for x in self.SNRvalues.split(',')]
            print(SNRvals)
            min_val_scale = SNRvals[0]
            max_val_scale = SNRvals[1]
            if (min_val_scale == max_val_scale):
                min_val_scale = -2
                max_val_scale = 8
                line_error = QMessageBox()
                line_error.setWindowTitle("SUNS GUI")
                line_error.setText("SNR thresholds cannot be the same")
                line_error.setIcon(QMessageBox.Information)
                x = line_error.exec_()
            preprocess_data = settings.myData['preprocess_data'].copy()
            for frame in range(0,preprocess_data.shape[0]):
                
                min_val_data = preprocess_data[frame,:,:].min()
                max_val_data = preprocess_data[frame,:,:].max()

                self.normalized = ((preprocess_data[frame,:,:]-min_val_data) / (max_val_data-min_val_data)) * (max_val_scale-min_val_scale) + min_val_scale
                self.data2[frame,:,:] = self.normalized
                
            #self.data2[self.data2<SNRvals[0]] = SNRvals[0]
            #self.data2[self.data2>SNRvals[1]] = SNRvals[1]
            
            line_success = QMessageBox()
            line_success.setWindowTitle("SUNS GUI")
            line_success.setText("SNR thresholds applied")
            line_success.setIcon(QMessageBox.Information)
            x = line_success.exec_()
            

        except IndexError:
            line_error = QMessageBox()
            line_error.setWindowTitle("SUNS GUI")
            line_error.setText("SNR values entered should be in the form: int, int")
            line_error.setIcon(QMessageBox.Critical)
            x = line_error.exec_()
            #raise ValueError("SNR values entered should be in the form: int, int")
        except ValueError:
            line_error = QMessageBox()
            line_error.setWindowTitle("SUNS GUI")
            line_error.setText("SNR values entered should be in the form: int, int")
            line_error.setIcon(QMessageBox.Critical)
            x = line_error.exec_()
        except AttributeError:
            line_error = QMessageBox()
            line_error.setWindowTitle("SUNS GUI")
            line_error.setText("Video has not been preprocessed")
            line_error.setIcon(QMessageBox.Critical)
            x = line_error.exec_()
        #self.data2[self.data2 < -2] = -2
        #self.data2[self.data2 > 8] = 8
    
    def loadMaskFunc(self):
        self.userMaskLoc, dummy = QFileDialog.getOpenFileName(self, "Load Mask")  
        if (self.userMaskLoc != ''): 
            print("The mask file location is:", self.userMaskLoc)

            self.userMaskLoc = str(self.userMaskLoc)
            self.userMacLoc_components = self.userMaskLoc.split('/')
            
            self.userMaskName = self.userMacLoc_components[-1].rsplit('.', -1)  #Obtain actual file name
            #Save the location of the mask path
            settings.myList['mask_path'] = self.userMaskLoc
            print(settings.myList['mask_path'])

            # Data processing for visualization functionalities 
            YST_full = scipy.io.loadmat(self.userMaskLoc)
            spatial_weights  = YST_full['Masks'].transpose((2,1,0))
            spatial_weights = np.uint8(spatial_weights > 0.2)

            # maskedges stores all the neuron edges in the mask
            maskedges = np.zeros((spatial_weights.shape[0], spatial_weights.shape[1], spatial_weights.shape[2]))
            for i in range(0,spatial_weights.shape[2]):
                #spatial_weight_seg = cv2.convertScaleAbs(spatial_weights[:,:,i])
                maskedges[:,:,i] = cv2.Canny(spatial_weights[:,:,i], 0.1, 0.9)


            #neuron colors: {R, G, B, rows, cols, active times}
            self.neuron_colors = {}
            self.temp_data = YST_full['times_active'][0]
            for neuron in range(0,maskedges.shape[2]):
                name = 'n{}'.format(neuron)
                rows,cols = np.where(maskedges[:,:,neuron] == 255) 
                self.neuron_colors[name] = [random.randint(0,255),random.randint(0,255),random.randint(0,255), rows,cols, self.temp_data[neuron][0]]


            neurons_data = list(self.neuron_colors.values())
            self.neuron_rows = []
            self.neuron_cols = []
            for data in neurons_data:
                self.neuron_rows.append(data[3])
                self.neuron_cols.append(data[4])
            self.neuron_rows = np.array(self.neuron_rows)
            self.neuron_cols = np.array(self.neuron_cols)

            print(self.neuron_rows.shape)
            print(self.neuron_cols.shape)
            
            print("Loc of First Neuron:", self.neuron_rows[0], self.neuron_cols[0])

            #Initialize/Empty selected neurons each time new masks loaded
            self.selected_neurons = set()

            
            maskLabel = QMessageBox()
            maskLabel.setWindowTitle("SUNS GUI")
            maskLabel.setText(self.userMaskName[0] + ' has been loaded')
            maskLabel.setIcon(QMessageBox.Information)
            x = maskLabel.exec_()

            settings.myList['GTpred'] = True
            self.checkbox.setEnabled(True)
            self.checkbox_temp.setEnabled(True)
            self.tempunmix.setEnabled(True)
        else: 
            print("No mask was selected")
    
    def open_training(self):
        self.td = Training_Dialog(self)
        self.td.show()

    def open_pre_process(self):
        self.pd = Pre_Process_Dialog(self)
        self.pd.show()

    def open_cell_seg(self):  #Opens the pop-up window
        self.nd = Cell_Seg_Dialog(self)
        self.nd.show()
    
    def open_temp_unmix(self):
        self.td = Temp_Unmix(self)
        self.td.show()
    
    def display_traces(self):
        self.checkbox_trace.setEnabled(True)
        self.Traces = True

        self.graphWidget = pg.PlotWidget()
        self.graphWidget1 = pg.PlotWidget()
        self.graphWidget2 = pg.PlotWidget()

        #self.graphWidget.addLegend(offset = (100, 0))

        self.unmixed_traces = scipy.io.loadmat('C:/Users/sungg/Downloads/Gong 2023 Summer/pyQT/TUnCaT/data/unmixed_traces/alpha= 1.000/YST_part22.mat')['traces_nmfdemix']
        self.num = np.arange(0,self.unmixed_traces.shape[0])
        
        self.plotItems = {}
        self.first_run = True
        for selected_neuron in self.selected_neurons:
            n = self.unmixed_traces[:,selected_neuron]
            
            if self.first_run == True:
                self.offset = 0
            if self.first_run == False: 
                self.offset = self.offset + self.prevMax + 150

            self.prevMax = n.max()
            n = n + self.offset
            neuron_name = 'n{}'.format(selected_neuron)
            pen = pg.mkPen(color=(self.neuron_colors[neuron_name][0], self.neuron_colors[neuron_name][1], self.neuron_colors[neuron_name][2]))
            
            a = self.graphWidget.plot(self.num, n, pen=pen, name = neuron_name)
            self.plotItems[selected_neuron] = a

            self.first_run = False

        
        #self.graphWidget.setYScale(0.5)



        """n0 = unmixed_traces[:,0]
        n1 = unmixed_traces[:,1] + n0.max() + 300
        n2 = unmixed_traces[:,2] + n1.max() + 300
        #n3 = unmixed_traces[:,3]


        print("Maxes in order:", n0.max(), n1.max(), n2.max())

        pen = pg.mkPen(color=(self.neuron_colors['n0'][0], self.neuron_colors['n0'][1], self.neuron_colors['n0'][2]))
        pen1 = pg.mkPen(color=(self.neuron_colors['n1'][0], self.neuron_colors['n1'][1], self.neuron_colors['n1'][2]))
        pen2 = pg.mkPen(color=(self.neuron_colors['n2'][0], self.neuron_colors['n2'][1], self.neuron_colors['n2'][2]))

        #self.graphWidget1.setBackground('w')
        #self.graphWidget2.setBackground('w')

        self.graphWidget.plot(num, n0, pen=pen, name = 'n0')
        self.graphWidget.plot(num, n1, pen=pen1, name = 'n1')
        self.graphWidget.plot(num, n2, pen=pen2, name = 'n2')"""
        
        self.graphWidget.setBackground('w')

        self.graphWidget.hideAxis('left')

        

        """
        self.graphWidget1.plot(num, n1, pen=pen1)
        self.graphWidget2.plot(num, n2, pen=pen2)
        """

        #self.graphWidget.setFixedHeight(100)
        #self.graphWidget1.setFixedHeight(100)
        #self.graphWidget2.setFixedHeight(100)

        self.graphWidgetLab = QLabel("Neuron 0")
        self.graphWidget1Lab = QLabel("Neuron 1")
        self.graphWidget2Lab = QLabel("Neuron 2")


        self.sublayoutBot = QVBoxLayout()
        self.sublayoutBotL = QVBoxLayout()


        self.layout.addLayout(self.sublayoutBot, 5,1, 1, 3)
        self.layout.addLayout(self.sublayoutBotL, 5,0)


        self.sublayoutBot.addWidget(self.graphWidget)
        #self.sublayoutBot.addWidget(self.graphWidget1)
        #self.sublayoutBot.addWidget(self.graphWidget2)

        """self.sublayoutBotL.addWidget(self.graphWidgetLab, alignment = (Qt.AlignmentFlag.AlignRight))
        self.sublayoutBotL.addWidget(self.graphWidget1Lab, alignment = (Qt.AlignmentFlag.AlignRight))
        self.sublayoutBotL.addWidget(self.graphWidget2Lab, alignment = (Qt.AlignmentFlag.AlignRight))"""

        self.sublayoutBot.addStretch()  #Aligns them to the top
        self.sublayoutBotL.addStretch()  #Aligns them to the top
        
        self.graphWidget.setFixedHeight(len(self.selected_neurons) * 150)

class Training_Dialog(QMainWindow): 
    def __init__(self, parent):
        super(Training_Dialog, self).__init__(parent)
        self.parent = parent

        self.setWindowTitle("SUNS GUI: Training")
        self.setGeometry(500, 500, 1100, 900) 
        self.setFixedSize(1100, 900)

    #%% Widgets
        # creating a widget object
        widget = QWidget()
#------------------------Top Horizontal----------------------------------#
        myFont= QFont()
        myFont.setBold(True)

        self.trainingLabel = QLabel("Movie Files")
        self.trainingLabel.setFont(myFont)

        self.GTLabel = QLabel("GT Masks")
        self.GTLabel.setFont(myFont)

        self.trainFramesLabel = QLabel("Number of Training Frames:")
        self.trainFrames = QLineEdit('2400')
        self.trainFrames.setFixedWidth(150)

        #self.minAreaVal.setMaximumWidth(240)
        #self.trainFrames.setFixedWidth(100)

#------------------------Left Vertical----------------------------------#
        self.v1 = QPushButton('Upload')
        self.v1.setEnabled(True)
        self.v1.clicked.connect(lambda: self.upload_files("v1"))
        self.v1Label = QLabel('No File')

        self.v2 = QPushButton('Upload')
        self.v2.setEnabled(True)
        self.v2.clicked.connect(lambda: self.upload_files("v2"))
        self.v2Label = QLabel('No File')

        self.v3 = QPushButton('Upload')
        self.v3.setEnabled(True)
        self.v3.clicked.connect(lambda: self.upload_files("v3"))
        self.v3Label = QLabel('No File')

        self.v4 = QPushButton('Upload')
        self.v4.setEnabled(True)
        self.v4.clicked.connect(lambda: self.upload_files("v4"))
        self.v4Label = QLabel('No File')
        
        """
        self.v5 = QPushButton('Upload')
        self.v5.setEnabled(True)
        self.v5.clicked.connect(lambda: self.upload_files("v5"))
        self.v5Label = QLabel('No File')

        self.v6 = QPushButton('Upload')
        self.v6.setEnabled(True)
        self.v6.clicked.connect(lambda: self.upload_files("v6"))
        self.v6Label = QLabel('No File')

        self.v7 = QPushButton('Upload')
        self.v7.setEnabled(True)
        self.v7.clicked.connect(lambda: self.upload_files("v7"))
        self.v7Label = QLabel('No File')

        self.v8 = QPushButton('Upload')
        self.v8.setEnabled(True)
        self.v8.clicked.connect(lambda: self.upload_files("v8"))
        self.v8Label = QLabel('No File')

        self.v9 = QPushButton('Upload')
        self.v9.setEnabled(True)
        self.v9.clicked.connect(lambda: self.upload_files("v9"))
        self.v9Label = QLabel('No File')
        """
        #Initialize Variables
        """self.v5 = self.v5Label = self.v6 = self.v6Label = self.v7 = self.v7Label = None
        self.v8 = self.v8Label = self.v9 = self.v9Label = None
        
        self.btnList = ['self.v5', 'self.v5Label', 'self.v6', 'self.v6Label',
                        'self.v7', 'self.v7Label', 'self.v8', 'self.v8Label',
                        'self.v9', 'self.v9Label']
        self.index = 0"""
#------------------------Right Vertical----------------------------------#
        self.GT1 = QPushButton('Upload')
        self.GT1.setEnabled(False)
        self.GT1.clicked.connect(lambda: self.upload_files("GT1"))
        self.GT1Label = QLabel('No File')

        self.GT2 = QPushButton('Upload')
        self.GT2.setEnabled(False)
        self.GT2.clicked.connect(lambda: self.upload_files("GT2"))
        self.GT2Label = QLabel('No File')

        self.GT3 = QPushButton('Upload')
        self.GT3.setEnabled(False)
        self.GT3.clicked.connect(lambda: self.upload_files("GT3"))
        self.GT3Label = QLabel('No File')

        self.GT4 = QPushButton('Upload')
        self.GT4.setEnabled(False)
        self.GT4.clicked.connect(lambda: self.upload_files("GT4"))
        self.GT4Label = QLabel('No File')

        self.GT5 = QPushButton('Upload')
        self.GT5.setEnabled(False)
        self.GT5.clicked.connect(lambda: self.upload_files("GT5"))
        self.GT5Label = QLabel('No File')

        self.GT6 = QPushButton('Upload')
        self.GT6.setEnabled(False)
        self.GT6.clicked.connect(lambda: self.upload_files("GT6"))
        self.GT6Label = QLabel('No File')

        self.GT7 = QPushButton('Upload')
        self.GT7.setEnabled(False)
        self.GT7.clicked.connect(lambda: self.upload_files("GT7"))
        self.GT7Label = QLabel('No File')

        self.GT8 = QPushButton('Upload')
        self.GT8.setEnabled(False)
        self.GT8.clicked.connect(lambda: self.upload_files("GT8"))
        self.GT8Label = QLabel('No File')

        self.GT9 = QPushButton('Upload')
        self.GT9.setEnabled(False)
        self.GT9.clicked.connect(lambda: self.upload_files("GT9"))
        self.GT9Label = QLabel('No File')


        self.runTrain = QPushButton('Run Training')
        self.runTrain.setEnabled(True)
        #self.preProcess.clicked.connect(self.pre_process)
        self.runTrain.clicked.connect(self.run_training)  

        self.addVideos = QPushButton('Add Videos')
        self.addVideos.setEnabled(True)
        #self.addVideos.clicked.connect(self.add_video_row)
        self.addVideos.setIcon(self.style().standardIcon(QStyle.SP_ArrowDown))


        self.layout = QGridLayout()
        self.Hlayout1 = QHBoxLayout() 
        self.Hlayout2 = QHBoxLayout()
        self.Hlayout3 = QHBoxLayout()
        self.Hlayout4 = QHBoxLayout()
        self.Hlayout5 = QHBoxLayout()
        self.Hlayout6 = QHBoxLayout()
        self.Hlayout7 = QHBoxLayout()
        self.Hlayout8 = QHBoxLayout()
        self.Hlayout9 = QHBoxLayout()
        self.Hlayout10 = QHBoxLayout()
        self.HlayoutLast = QHBoxLayout()


        self.HlayoutR1 = QHBoxLayout()
        self.HlayoutR2 = QHBoxLayout()
        self.HlayoutR3 = QHBoxLayout()
        self.HlayoutR4 = QHBoxLayout()

        widget.setLayout(self.layout)
        self.layout.addLayout(self.Hlayout1, 0,0,1,2) #spans two columns
        self.layout.addLayout(self.Hlayout2, 1,0,1,2)
        self.layout.addLayout(self.Hlayout3, 2,0,1,2)
        self.layout.addLayout(self.Hlayout4, 3,0,1,2)
        self.layout.addLayout(self.Hlayout5, 4,0,1,2)
        self.layout.addLayout(self.Hlayout6, 5,0,1,2)
        self.layout.addLayout(self.Hlayout7, 6,0,1,2)
        self.layout.addLayout(self.Hlayout8, 7,0,1,2)
        self.layout.addLayout(self.Hlayout9, 8,0,1,2)
        self.layout.addLayout(self.Hlayout10, 9,0,1,2)

        self.HLayoutList = [self.Hlayout7, self.Hlayout8, self.Hlayout9, self.Hlayout10]
        self.Hlayout2.addWidget(self.trainingLabel,alignment = (Qt.AlignmentFlag.AlignCenter))
        self.Hlayout2.addWidget(self.GTLabel,alignment = (Qt.AlignmentFlag.AlignCenter))

        self.Hlayout3.addWidget(self.v1, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout3.addWidget(self.v1Label,alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout3.addWidget(self.GT1,alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout3.addWidget(self.GT1Label,alignment = (Qt.AlignmentFlag.AlignLeft))

        self.Hlayout4.addWidget(self.v2, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout4.addWidget(self.v2Label, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout4.addWidget(self.GT2, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout4.addWidget(self.GT2Label, alignment = (Qt.AlignmentFlag.AlignLeft))

        self.Hlayout5.addWidget(self.v3, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout5.addWidget(self.v3Label, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout5.addWidget(self.GT3, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout5.addWidget(self.GT3Label, alignment = (Qt.AlignmentFlag.AlignLeft))
        
        self.Hlayout6.addWidget(self.v4, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout6.addWidget(self.v4Label, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout6.addWidget(self.GT4, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout6.addWidget(self.GT4Label, alignment = (Qt.AlignmentFlag.AlignLeft))

        self.num_rows = self.layout.rowCount()
        self.end_row = self.layout.rowCount()
        self.layout.addLayout(self.HlayoutLast, self.end_row, 0,1,2)
        #self.layout.addWidget(self.addVideos, self.end_row,0,1,2, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.HlayoutLast.addWidget(self.trainFramesLabel, alignment = (Qt.AlignmentFlag.AlignRight))
        self.HlayoutLast.addWidget(self.trainFrames, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.HlayoutLast.addWidget(self.runTrain, alignment = (Qt.AlignmentFlag.AlignRight))


        self.setCentralWidget(widget)
        print("Free GPU Memory:", get_gpu_memory(), " MB")


    def run_training(self):
        #Close the current training/testing loading screen 
        settings.myList['num_train_per'] = int(self.trainFrames.text())
        
        """
        os.chdir('C:/Users/sungg/Shallow-UNet-Neuron-Segmentation_SUNS/demo/GUI_files')

        with open("C:/Users/sungg/Shallow-UNet-Neuron-Segmentation_SUNS/demo/GUI_files/demo_train_CNN_params_Exp.py") as d:
                exec(d.read())
        """
        #Need to change directory back?
        

        # Add Trained Videos to ComboBox
        for key, value in settings.myVideos.items():
            if key.startswith('v') == True and key.endswith('Name') == True and value !='':
                self.parent.combobox.addItems([settings.myVideos['{}'.format(key)]])

        #Set the image as the first video
        #self.parent.setImage()
        #DO I ADD UPDATEDATA here? To immediately start playing


        #self.parent.combobox.addItems([settings.myVideos['v1Name'], settings.myVideos['v2Name'],
        #                        settings.myVideos['v3Name'], settings.myVideos['v4Name']])
        
        """
        self.stackViewer = VideoPlayer(self)
        self.stackViewer.show()
        self.stackViewer.load_data()
        self.stackViewer.updateData()
        """
    
    def upload_files(self, button_name):
        fileName, dummy = QFileDialog.getOpenFileName(self, "Open input file")
        fileName = str(fileName)
        print("Filename:", fileName)
        print("num_train_per:", settings.myList['num_train_per'])
        if fileName.endswith(".h5"):  #In this case an input video 
            print("This is an h5 file and will be converted to a numpy array")
            hf_in = h5py.File(str(fileName), 'r')
            print("hdf5 loaded")
            keys1 = list(hf_in.keys())
            
            #data = np.array(hf_in[keys1[0]][:]) 
            data = hf_in[keys1[0]]
            file_path_components = fileName.split('/')
            vidName = file_path_components[-1].rsplit('.', 1)
            print(vidName)

            settings.myVideos['{}'.format(button_name)] = data  #Set data
            settings.myVideos['{}'.format(button_name)+'Name'] = vidName[0] #Set name
            settings.myVideos['{}'.format(button_name)+'Loc'] = fileName  #set file path 
            
            if button_name =='v1':
                self.v1Label.setText(vidName[0]+'.'+vidName[1])
                self.GT1.setEnabled(True)
            elif button_name == 'v2':
                self.v2Label.setText(vidName[0]+'.'+vidName[1])
                self.GT2.setEnabled(True)
            elif button_name == 'v3':
                self.v3Label.setText(vidName[0]+'.'+vidName[1])
                self.GT3.setEnabled(True)
            elif button_name == 'v4':
                self.v4Label.setText(vidName[0]+'.'+vidName[1])
                self.GT4.setEnabled(True)

            print("button_name {}".format(button_name))
            print(settings.myVideos['v1'].shape)
            
        if fileName.endswith(".mat"):  #Mask being loaded
            try:
                mask_in = scipy.io.loadmat(fileName)
            except NotImplementedError:
                mask_in = mat73.loadmat(fileName)
            
            keys = list(mask_in.keys())
            print(keys)

            for index in range(0,len(keys)): 
                try: 
                    mask_test = np.array(mask_in[keys[index]]).transpose((2,1,0))
                    index = button_name[2]  #Mask index 
                    print("Index:", index)
                    print("Corresponding Video shape:", settings.myVideos['v{}'.format(index)].shape)
                    if mask_test.shape[1:3] == settings.myVideos['v{}'.format(index)].shape[1:3]: 
                        #Check that mask shape is same as video shape
                        mask = mask_test
                        print("Corresponding Mask determined")
                except: 
                    continue
            
            #mask = np.array(mask_in[keys[0]]).transpose((2,1,0))
            print('GT mask has been loaded with dim:', mask.shape)

            file_path_components = fileName.split('/')
            maskName = file_path_components[-1].rsplit('.', 1)
            print(maskName)

            settings.myVideos['{}'.format(button_name)] = mask  #Set data
            settings.myVideos['{}'.format(button_name)+'Name'] = maskName[0] #Set name
            settings.myVideos['{}'.format(button_name)+'Loc'] = fileName


            if button_name =='GT1':
                self.GT1Label.setText(maskName[0])
            elif button_name == 'GT2':
                self.GT2Label.setText(maskName[0])
            elif button_name == 'GT3':
                self.GT3Label.setText(maskName[0])
                #self.GT3Label.setText(maskName[0]+'.'+maskName[1])
            elif button_name == 'GT4':
                self.GT4Label.setText(maskName[0])
            print(settings.myVideos)
        else: 
            print("Please upload a .h5 file for the movie or a .mat file for the mask")
            

    def add_video_row(self):
        print("Adding Video Row")
        self.end_row += 1
        
        globals()[self.btnList[self.index]] = QPushButton('Upload')
        
        #self.v5.setEnabled(True)
        #self.v5.clicked.connect(lambda: self.upload_files("v1"))
        globals()[self.btnList[self.index+1]] = QLabel('No File')
        
        print(self.btnList[self.index])
        print(self.v5)
        
        self.HLayoutList[self.index].addWidget(self.v5, alignment = (Qt.AlignmentFlag.AlignRight))
        self.HLayoutList[self.index].addWidget(self.v5Label, alignment = (Qt.AlignmentFlag.AlignLeft))
        #self.HLayoutList[0].addWidget(self.GT5,alignment = (Qt.AlignmentFlag.AlignRight))
        #self.HLayoutList[0].addWidget(self.GT5Label,alignment = (Qt.AlignmentFlag.AlignLeft))
        self.index+=2
        #self.runTrain.hide()
        #self.addVideos.hide()
        #self.layout.addWidget(self.runTrain, 7,0,1,2, alignment = (Qt.AlignmentFlag.AlignRight))
        #self.layout.addWidget(self.addVideos, self.end_row,0,1,2, alignment = (Qt.AlignmentFlag.AlignLeft))
        #self.layout.show()
        #self.layout.addLayout(self.Hlayout6, 5,0,1,2)














class Pre_Process_Dialog(QMainWindow):
    def __init__(self, parent):
        super(Pre_Process_Dialog, self).__init__(parent)
        self.parent = parent
        self.setWindowTitle("SUNS GUI: Pre-Process")
        self.setGeometry(2250, 500, 850, 650) 
        self.setFixedSize(850, 650)
        widget = QWidget()



        myFont= QFont()
        myFont.setBold(True)

        #self.selectedModel = QLabel("No Model Selected")
        self.preLabel = QLabel()
        self.preLabel.setText("Pre-Process Parameters")
        self.preLabel.setFont(myFont)


        self.preprocessButton = QPushButton('Preprocess')
        self.preprocessButton.setEnabled(True)
        self.preprocessButton.clicked.connect(self.pre_process_start)
        self.preprocessButton.setFixedWidth(500) # originally 320
        self.preprocessButton.setFixedHeight(100)

        self.gaussSize = QLineEdit('37.5') #50*Mag (Mag = 6/8)
        self.gaussSize.setFixedWidth(100)
        self.gaussSize_Label = QLabel("Gauss Size:")

        self.numMedian = QLineEdit('1000') #50*Mag (Mag = 6/8)
        self.numMedian.setFixedWidth(100)
        self.numMedian_Label = QLabel("Num Median:")
        #self.numMedian_Label.setFixedWidth(300)

        self.defaultKernel = QRadioButton("Use default temporal filter kernel")
        self.defaultKernel.setChecked(True)
        self.expKernel = QRadioButton("Use single exponential decay function")


        self.useSF = QCheckBox("useSF")
        self.useTF = QCheckBox("useTF")
        self.useTF.setChecked(True)
        self.useSNR = QCheckBox("useSNR")
        self.useSNR.setChecked(True)
        self.med_subtract = QCheckBox("med_subtract")
        self.prealloc = QCheckBox("prealloc")
        self.useWT = QCheckBox("useWT")
        self.load_exist = QCheckBox("load_exist")
        self.use_validation = QCheckBox("use_validation")
        self.use_validation.setChecked(True)
        self.useMP = QCheckBox("useMP")
        self.useMP.setChecked(True)
        self.BATCH_SIZE = QLineEdit('20')
        #self.minAreaVal.setMaximumWidth(240)
        self.BATCH_SIZE_Label = QLabel("Batch Size:")
        self.BATCH_SIZE.setFixedWidth(150)

        # Layouts
        self.layout = QGridLayout()

        self.Vlayout0 = QVBoxLayout()
        self.Vlayout1 = QVBoxLayout()

        self.HlayoutL1 = QHBoxLayout()
        self.HlayoutL2 = QHBoxLayout()
        #self.HlayoutL3 = QHBoxLayout()

        self.HlayoutR = QHBoxLayout()

        widget.setLayout(self.layout)
        self.layout.addLayout(self.Vlayout0, 0,0)
        self.Vlayout0.addWidget(self.preLabel, alignment = (Qt.AlignmentFlag.AlignCenter))

        self.Vlayout0.addLayout(self.HlayoutL1)
        self.Vlayout0.addLayout(self.HlayoutL2)
        #self.Vlayout0.addLayout(self.HlayoutL3)

        self.HlayoutL1.addWidget(self.gaussSize_Label, alignment = (Qt.AlignmentFlag.AlignRight))
        self.HlayoutL1.addWidget(self.gaussSize, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.HlayoutL2.addWidget(self.numMedian_Label, alignment = (Qt.AlignmentFlag.AlignRight))
        self.HlayoutL2.addWidget(self.numMedian, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Vlayout0.addWidget(self.defaultKernel)
        self.Vlayout0.addWidget(self.expKernel)


        """self.HlayoutL1.addWidget(self.gaussSize_Label)
        self.HlayoutL1.addWidget(self.gaussSize)
        self.HlayoutL2.addWidget(self.numMedian_Label)
        self.HlayoutL2.addWidget(self.numMedian)"""

        self.Vlayout0.addWidget(self.preprocessButton, alignment = (Qt.AlignmentFlag.AlignCenter))
        #self.Vlayout0.addStretch()  #Aligns them to the top

        self.layout.addLayout(self.Vlayout1, 0, 1)
        self.Vlayout1.addWidget(self.useSF, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Vlayout1.addWidget(self.useTF, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Vlayout1.addWidget(self.useSNR, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Vlayout1.addWidget(self.med_subtract, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Vlayout1.addWidget(self.prealloc, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Vlayout1.addWidget(self.useWT, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Vlayout1.addWidget(self.load_exist, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Vlayout1.addWidget(self.use_validation, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Vlayout1.addWidget(self.useMP, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Vlayout1.addLayout(self.HlayoutR)
        self.HlayoutR.addWidget(self.BATCH_SIZE_Label, alignment = (Qt.AlignmentFlag.AlignRight))
        self.HlayoutR.addWidget(self.BATCH_SIZE, alignment = (Qt.AlignmentFlag.AlignLeft))

        self.setCentralWidget(widget)

        self.show()
      

    def pre_process_start(self, parent):
        
        print(self.parent)
        print("Emptying pre-process data...")
        settings.myData['preprocess_data'] = 0

        print("Free GPU Memory:", get_gpu_memory(), " MB")

        filename_TF_template = settings.myList['SUNS_path']+'/demo/YST_spike_tempolate.h5' # File name storing the temporal filter kernel
        h5f = h5py.File(filename_TF_template,'r')
        Poisson_filt_default = np.array(h5f['filter_tempolate']).squeeze().astype('float32')
        h5f.close()
        Poisson_filt_default = Poisson_filt_default[Poisson_filt_default>np.exp(-1)] # temporal filter kernel
        Poisson_filt_default = Poisson_filt_default/Poisson_filt_default.sum()

        # # Alternative temporal filter kernel using a single exponential decay function
        decay = 0.8 # decay time constant (unit: second)
        rate_hz = 10
        leng_tf = np.ceil(rate_hz*decay)+1
        Poisson_filt_exp = np.exp(-np.arange(leng_tf)/rate_hz/decay)
        Poisson_filt_exp = (Poisson_filt_exp / Poisson_filt_exp.sum()).astype('float32')


        print("Pre-Processed Pressed")
        settings.Params_pre['useSF'] = True if self.useSF.isChecked() == True else False
        settings.Params_pre['useTF'] = True if self.useTF.isChecked() == True else False
        settings.Params_pre['useSNR'] = True if self.useSNR.isChecked() == True else False
        settings.Params_pre['med_subtract'] = True if self.med_subtract.isChecked() == True else False
        settings.Params_pre['prealloc'] = True if self.prealloc.isChecked() == True else False
        settings.Params_pre['useWT'] = True if self.useWT.isChecked() == True else False
        settings.Params_pre['load_exist'] = True if self.load_exist.isChecked() == True else False
        settings.Params_pre['use_validation'] = True if self.use_validation.isChecked() == True else False
        settings.Params_pre['useMP'] = True if self.useMP.isChecked() == True else False
        settings.Params_pre['BATCH_SIZE'] = float(self.BATCH_SIZE.text())
        settings.Params_pre['gauss_filt_size'] = float(self.gaussSize.text())
        settings.Params_pre['num_median_approx'] = int(self.numMedian.text())
        settings.Params_pre['Poisson_filt'] = Poisson_filt_default if self.defaultKernel.isChecked() == True else Poisson_filt_exp
        self.parent.pre_process()
        self.parent.cellSeg.setEnabled(True)

        print(settings.Params_pre)
        print("Free GPU Memory:", get_gpu_memory(), " MB")

        #self.preProcessQ.setGeometry(QRect(100, 100, 400, 200))
        
        
class Cell_Seg_Dialog(QMainWindow):
    def __init__(self, parent):
        super(Cell_Seg_Dialog, self).__init__(parent)
        self.setWindowTitle("SUNS GUI: Cell Segmentation")

            # setting geometry,moves the initial pop-up around x,y,width height?

            #self.setGeometry(100, 100, 1700, 600)       
        self.setGeometry(2250, 1250, 850, 600) 
        self.setFixedSize(850, 600)

        #parent.setWindowTitle("Testing")    
        
        #%% Widgets
            # creating a widget object
        widget = QWidget()
        #self.CNNlabel = QLabel("Load CNN Model")

        #Play/Pause Button
        self.modelButton = QPushButton('Select CNN Model')
        self.modelButton.setEnabled(True)
        self.modelButton.setIcon(self.style().standardIcon(QStyle.SP_FileDialogContentsView))
        self.modelButton.clicked.connect(self.load_model)
        self.modelButton.setFixedWidth(320)
        self.modelButton.setFixedHeight(100)


        self.addParams = QPushButton('Import Parameters')
        self.addParams.setEnabled(True)
        self.addParams.setIcon(self.style().standardIcon(QStyle.SP_ToolBarHorizontalExtensionButton))
        self.addParams.clicked.connect(self.import_hyper)
        self.addParams.setFixedWidth(320)
        self.addParams.setFixedHeight(100)

        self.genMasks = QPushButton('Generate Masks')
        self.genMasks.setEnabled(True)
        self.genMasks.setIcon(self.style().standardIcon(QStyle.SP_FileDialogListView))
        self.genMasks.clicked.connect(self.get_Masks)
        self.genMasks.setFixedWidth(320)
        self.genMasks.setFixedHeight(100)
        self.genMasks.setEnabled(False)


        myFont= QFont()
        myFont.setBold(True)

        #self.selectedModel = QLabel("No Model Selected")
        self.selectedModel = QLabel()
        self.selectedModel.setText("No Model Selected")
        self.selectedModel.setFont(myFont)
        
        self.Hypelabel = QLabel("Hyperparameter Values")
        self.Hypelabel.setFont(myFont)


        self.saveFileLabel = QLabel("Save Mask:")
        #self.saveFileLabel.setFixedWidth(100)
        self.saveFileName = QLineEdit('Output_Masks_'+ settings.myList['video_name'])
        #self.minAreaVal.setMaximumWidth(240)
        self.saveFileName.setFixedWidth(200)


        self.minAreaLabel = QLabel("Min Area:")
        #self.minAreaLabel.setFixedWidth(150)
        self.minAreaVal = QLineEdit('34.0')
        #self.minAreaVal.setMaximumWidth(240)
        self.minAreaVal.setFixedWidth(150)
        #self.minAreaVal.returnPressed.connect(self.setSNR)

        self.avrgAreaLabel = QLabel("Average Area:")
        self.avrgAreaVal = QLineEdit('100.0')
        #self.minAreaVal.setMaximumWidth(240)
        self.avrgAreaVal.setFixedWidth(150)

        self.threshpmapLabel = QLabel("Thresh Pmap:")
        self.threshpmapVal = QLineEdit('130')
        #self.minAreaVal.setMaximumWidth(240)
        self.threshpmapVal.setFixedWidth(150)
        #self.minAreaVal.returnPressed.connect(self.setSNR)

        self.threshmaskLabel = QLabel("Thresh Mask:")
        self.threshmaskVal = QLineEdit('0.5')
        #self.minAreaVal.setMaximumWidth(240)
        self.threshmaskVal.setFixedWidth(150)
        #self.minAreaVal.returnPressed.connect(self.setSNR)

        self.threshcom0Label = QLabel("COM Max:")
        self.threshcom0Val = QLineEdit('1.5')
        #self.minAreaVal.setMaximumWidth(240)
        self.threshcom0Val.setFixedWidth(150)
        #self.minAreaVal.returnPressed.connect(self.setSNR)

        self.threshcomLabel = QLabel("COM Min:")
        self.threshcomVal = QLineEdit('3.0')
        #self.minAreaVal.setMaximumWidth(240)
        self.threshcomVal.setFixedWidth(150)
        #self.minAreaVal.returnPressed.connect(self.setSNR)

        self.threshiouLabel = QLabel("Thresh IOU:")
        self.threshiouVal = QLineEdit('0.5')
        #self.minAreaVal.setMaximumWidth(240)
        self.threshiouVal.setFixedWidth(150)
        #self.minAreaVal.returnPressed.connect(self.setSNR)

        self.threshconsumeLabel = QLabel("Thresh Cons:")
        self.threshconsumeVal = QLineEdit('0.75')
        #self.minAreaVal.setMaximumWidth(240)
        self.threshconsumeVal.setFixedWidth(150)
        #self.minAreaVal.returnPressed.connect(self.setSNR)

        self.consLabel = QLabel("Cons:")
        self.consVal = QLineEdit('3')
        #self.minAreaVal.setMaximumWidth(240)
        self.consVal.setFixedWidth(150)
        #self.minAreaVal.returnPressed.connect(self.setSNR)


        #Define Layouts
        self.layout = QGridLayout()

        self.Vlayout0 = QVBoxLayout()
        self.Vlayout1 = QVBoxLayout()

        self.HlayoutL = QHBoxLayout()
        self.Hlayout0 = QHBoxLayout()
        self.Hlayout1 = QHBoxLayout()
        self.Hlayout2 = QHBoxLayout()
        self.Hlayout3 = QHBoxLayout()
        self.Hlayout4 = QHBoxLayout()
        self.Hlayout5 = QHBoxLayout()
        self.Hlayout6 = QHBoxLayout()
        self.Hlayout7 = QHBoxLayout()
        self.Hlayout8 = QHBoxLayout()

        # setting this layout to the widget
        widget.setLayout(self.layout)
        self.layout.addLayout(self.Vlayout0, 0,0)
        self.Vlayout0.addWidget(self.selectedModel, alignment = (Qt.AlignmentFlag.AlignCenter))
        self.Vlayout0.addWidget(self.modelButton, alignment = (Qt.AlignmentFlag.AlignCenter))
        self.Vlayout0.addWidget(self.addParams, alignment = (Qt.AlignmentFlag.AlignCenter))
        self.Vlayout0.addWidget(self.genMasks, alignment = (Qt.AlignmentFlag.AlignCenter))
        self.Vlayout0.addLayout(self.HlayoutL)
        self.HlayoutL.addWidget(self.saveFileLabel, alignment = (Qt.AlignmentFlag.AlignRight))
        self.HlayoutL.addWidget(self.saveFileName, alignment = (Qt.AlignmentFlag.AlignLeft))


        self.layout.addLayout(self.Vlayout1, 0, 1)
        self.Vlayout1.addWidget(self.Hypelabel,alignment = (Qt.AlignmentFlag.AlignCenter))

        self.Vlayout1.addLayout(self.Hlayout0)
        self.Vlayout1.addLayout(self.Hlayout1)
        self.Vlayout1.addLayout(self.Hlayout2)
        self.Vlayout1.addLayout(self.Hlayout3)
        self.Vlayout1.addLayout(self.Hlayout4)
        self.Vlayout1.addLayout(self.Hlayout5)
        self.Vlayout1.addLayout(self.Hlayout6)
        self.Vlayout1.addLayout(self.Hlayout7)
        self.Vlayout1.addLayout(self.Hlayout8)

        #self.sublayout.addWidget(self.modelButton)
        
        self.Vlayout1.addStretch()  #Aligns them to the top
        
        
        # adding label in the layout
    
        #self.layout.addWidget(self.CNNlabel, 0, 0)
        self.Hlayout0.addWidget(self.minAreaLabel, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout0.addWidget(self.minAreaVal, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout1.addWidget(self.avrgAreaLabel, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout1.addWidget(self.avrgAreaVal, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout2.addWidget(self.threshpmapLabel, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout2.addWidget(self.threshpmapVal, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout3.addWidget(self.threshmaskLabel, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout3.addWidget(self.threshmaskVal, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout4.addWidget(self.threshcom0Label, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout4.addWidget(self.threshcom0Val, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout5.addWidget(self.threshcomLabel, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout5.addWidget(self.threshcomVal, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout6.addWidget(self.threshiouLabel, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout6.addWidget(self.threshiouVal, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout7.addWidget(self.threshconsumeLabel, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout7.addWidget(self.threshconsumeVal, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout8.addWidget(self.consLabel, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout8.addWidget(self.consVal, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.setCentralWidget(widget)


        #Status of Player

        # showing all the widgets
        self.show()

    def load_model(self, modelName=''):

        modelNameLoc, dummy = QFileDialog.getOpenFileName(self, "Open input file")   
        self.modelNameLoc = str(modelNameLoc)
        if (self.modelNameLoc != ''):
            #print(self.modelName[0])
            self.modelName_components = self.modelNameLoc.split('/')
            
            self.modelName = self.modelName_components[-1].rsplit('.', -1)  #Obtain actual file name
            print(self.modelName[0])
            self.selectedModel.setText(self.modelName[0] + ' selected')

            #NOTE: SUNS should be in the same folder as pyQT so navigating will be easier
            
            #------------Obtained from demo_test_batch.py 

            #filename_CNN = os.path.join(weights_path, 'Model_CV{}.h5'.format(CV)) # The path of the CNN model.
            self.filename_CNN = self.modelNameLoc
            # If you used cross_validation == 'use_all' in training, you need to change the "CV" in "format(CV)"
            # to the number of tranining videos used. 
            
            # load optimal post-processing parameters        
            os.chdir("C:/Users/sungg/Shallow-UNet-Neuron-Segmentation_SUNS/demo")
            cwd = os.getcwd()
            print("Current Directory is:", cwd)

            
            self.dir_video = os.getcwd() + '/data'
            print("Directory of data:", self.dir_video)
            self.dir_parent = os.path.join(self.dir_video, 'noSF')
            self.dir_output = os.path.join(self.dir_parent, 'output_masks') # folder to save the segmented masks and the performance scores
            self.dir_params = os.path.join(self.dir_parent, 'output_masks')
            print(self.dir_params)
            
            self.CV = self.modelName[0][8]  #NOTE: Must not change the name of the models
            print("Self.CV is:", self.CV)
            Optimization_Info = loadmat(os.path.join(self.dir_params, 'Optimization_Info_{}.mat'.format(self.CV)))
            # If you used cross_validation == 'use_all' in training, you need to change the "CV" in "format(CV)"
            # to the number of tranining videos used. 
            Params_post_mat = Optimization_Info['Params'][0]
            # dictionary of all optimized post-processing parameters.
            self.Params_post={
                # minimum area of a neuron (unit: pixels).
                'minArea': Params_post_mat['minArea'][0][0,0], 
                # average area of a typical neuron (unit: pixels) 
                'avgArea': Params_post_mat['avgArea'][0][0,0],
                # uint8 threshould of probablity map (uint8 variable, = float probablity * 256 - 1)
                'thresh_pmap': Params_post_mat['thresh_pmap'][0][0,0], 
                # values higher than "thresh_mask" times the maximum value of the mask are set to one.
                'thresh_mask': Params_post_mat['thresh_mask'][0][0,0], 
                # maximum COM distance of two masks to be considered the same neuron in the initial merging (unit: pixels)
                'thresh_COM0': Params_post_mat['thresh_COM0'][0][0,0], 
                # maximum COM distance of two masks to be considered the same neuron (unit: pixels)
                'thresh_COM': Params_post_mat['thresh_COM'][0][0,0], 
                # minimum IoU of two masks to be considered the same neuron
                'thresh_IOU': Params_post_mat['thresh_IOU'][0][0,0], 
                # minimum consume ratio of two masks to be considered the same neuron
                'thresh_consume': Params_post_mat['thresh_consume'][0][0,0], 
                # minimum consecutive number of frames of active neurons
                'cons':Params_post_mat['cons'][0][0,0]}
            
            #------------Obtained from demo_test_batch.py 

            """
            self.minAreaVal.setText(str(self.Params_post['minArea']))
            self.avrgAreaVal.setText(str(self.Params_post['avgArea']))
            self.threshpmapVal.setText(str(self.Params_post['thresh_pmap']))
            self.threshmaskVal.setText(str(self.Params_post['thresh_mask']))
            self.threshcom0Val.setText(str(self.Params_post['thresh_COM0']))
            self.threshcomVal.setText(str(self.Params_post['thresh_COM']))
            self.threshiouVal.setText(str(self.Params_post['thresh_IOU']))
            self.threshconsumeVal.setText(str(self.Params_post['thresh_consume']))
            self.consVal.setText(str(self.Params_post['cons']))

            """
            print(type(self.Params_post['minArea']))
            print(type(self.Params_post['avgArea']))
            print(type(self.Params_post['thresh_pmap']))
            print(type(self.Params_post['thresh_mask']))
            print(type(self.Params_post['thresh_COM0']))
            print(type(self.Params_post['thresh_COM']))
            print(type(self.Params_post['thresh_IOU']))
            print(type(self.Params_post['thresh_consume']))
            print(type(self.Params_post['cons']))

            self.genMasks.setEnabled(True)
        else: 
            print("No model selected")





        """
        post_Message = QMessageBox()
        post_Message.setWindowTitle("SUNS GUI")
        post_Message.setText("Post-Processing parameters automatically set")
        post_Message.setIcon(QMessageBox.Information)
        x = post_Message.exec_()
        print("Post-Processing Parameters are:", self.Params_post)
        """

    def import_hyper(self):
        print('Import_hyper')
        print(str(settings.myList['video_name']))

        hyperParamLoc, dummy = QFileDialog.getOpenFileName(self, "Open hyperparameter file")   
        self.hyperParamLoc = str(hyperParamLoc)

        self.hyperParamLoc_components = self.hyperParamLoc.split('/')
        
        self.hyperParamName = self.hyperParamLoc_components[-1].rsplit('.', -1)  #Obtain actual file name
        print(self.hyperParamName[0]) 
        print(hyperParamLoc)
        
        self.hyperParamPath = '/'.join(self.hyperParamLoc_components[0:-1])
        print(self.hyperParamPath)
        Optimization_Info = loadmat(os.path.join(self.hyperParamPath, self.hyperParamName[0] + '.mat'))

        try: 
            Params_post_mat = Optimization_Info['Params'][0]
            # dictionary of all optimized post-processing parameters.
            self.Params_post={
                # minimum area of a neuron (unit: pixels).
                'minArea': Params_post_mat['minArea'][0][0,0], 
                # average area of a typical neuron (unit: pixels) 
                'avgArea': Params_post_mat['avgArea'][0][0,0],
                # uint8 threshould of probablity map (uint8 variable, = float probablity * 256 - 1)
                'thresh_pmap': Params_post_mat['thresh_pmap'][0][0,0], 
                # values higher than "thresh_mask" times the maximum value of the mask are set to one.
                'thresh_mask': Params_post_mat['thresh_mask'][0][0,0], 
                # maximum COM distance of two masks to be considered the same neuron in the initial merging (unit: pixels)
                'thresh_COM0': Params_post_mat['thresh_COM0'][0][0,0], 
                # maximum COM distance of two masks to be considered the same neuron (unit: pixels)
                'thresh_COM': Params_post_mat['thresh_COM'][0][0,0], 
                # minimum IoU of two masks to be considered the same neuron
                'thresh_IOU': Params_post_mat['thresh_IOU'][0][0,0], 
                # minimum consume ratio of two masks to be considered the same neuron
                'thresh_consume': Params_post_mat['thresh_consume'][0][0,0], 
                # minimum consecutive number of frames of active neurons
                'cons':Params_post_mat['cons'][0][0,0]}
            
            self.minAreaVal.setText(str(self.Params_post['minArea']))
            self.avrgAreaVal.setText(str(self.Params_post['avgArea']))
            self.threshpmapVal.setText(str(self.Params_post['thresh_pmap']))
            self.threshmaskVal.setText(str(self.Params_post['thresh_mask']))
            self.threshcom0Val.setText(str(self.Params_post['thresh_COM0']))
            self.threshcomVal.setText(str(self.Params_post['thresh_COM']))
            self.threshiouVal.setText(str(self.Params_post['thresh_IOU']))
            self.threshconsumeVal.setText(str(self.Params_post['thresh_consume']))
            self.consVal.setText(str(self.Params_post['cons']))
            
            print(self.Params_post)

        except FileNotFoundError:
            print("Please import a .mat file with the desired hyperparameters")
            param_error_msg = QMessageBox()
            param_error_msg.setWindowTitle("SUNS GUI")
            param_error_msg.setText("Please import a .mat file with the desired hyperparameters")
            param_error_msg.setIcon(QMessageBox.Critical)
            x = param_error_msg.exec_()
        except KeyError:     # If a file that is not in the format of original Optimization.mat is imported 
            # NEED TO EDIT
            self.Params_post={'minArea': Optimization_Info['minArea'][0][0] }
            self.Params_post={
                # minimum area of a neuron (unit: pixels).
                'minArea': Optimization_Info['minArea'][0][0], 
                # average area of a typical neuron (unit: pixels) 
                'avgArea': Optimization_Info['avgArea'][0][0],
                # uint8 threshould of probablity map (uint8 variable, = float probablity * 256 - 1)
                'thresh_pmap': Optimization_Info['thresh_pmap'][0][0], 
                # values higher than "thresh_mask" times the maximum value of the mask are set to one.
                'thresh_mask': Optimization_Info['thresh_mask'][0][0], 
                # maximum COM distance of two masks to be considered the same neuron in the initial merging (unit: pixels)
                'thresh_COM0': Optimization_Info['thresh_COM0'][0][0], 
                # maximum COM distance of two masks to be considered the same neuron (unit: pixels)
                'thresh_COM': Optimization_Info['thresh_COM'][0][0], 
                # minimum IoU of two masks to be considered the same neuron
                'thresh_IOU': Optimization_Info['thresh_IOU'][0][0], 
                # minimum consume ratio of two masks to be considered the same neuron
                'thresh_consume': Optimization_Info['thresh_consume'][0][0], 
                # minimum consecutive number of frames of active neurons
                'cons':Optimization_Info['cons'][0][0]}
            print(self.Params_post)

            self.minAreaVal.setText(str(self.Params_post['minArea']))
            self.avrgAreaVal.setText(str(self.Params_post['avgArea']))
            self.threshpmapVal.setText(str(self.Params_post['thresh_pmap']))
            self.threshmaskVal.setText(str(self.Params_post['thresh_mask']))
            self.threshcom0Val.setText(str(self.Params_post['thresh_COM0']))
            self.threshcomVal.setText(str(self.Params_post['thresh_COM']))
            self.threshiouVal.setText(str(self.Params_post['thresh_IOU']))
            self.threshconsumeVal.setText(str(self.Params_post['thresh_consume']))
            self.consVal.setText(str(self.Params_post['cons']))
               
    def get_Masks(self, parent):
        print("Getting Masks")
        settings.myList['GTpred'] = True
        print("State of self.GTpred", settings.myList['GTpred'])
        from suns.run_suns_GUI import suns_batch

        
        
        #sys.path.append(settings.myList['SUNS_path'] + '/suns') # the path containing "suns" folder
        #sys.path.append('C:/Users/sungg/Shallow-UNet-Neuron-Segmentation_SUNS')
        #os.environ['KERAS_BACKEND'] = 'tensorflow'

        #os.chdir(settings.myList['SUNS_path'] + '/suns')
        #print("the current working directory:", os.getcwd())
        #print("The system paths:", sys.path)
        
        #------------Obtained from demo_test_batch.py 
        #Exp_ID is the pre-processed test video 

        # %% set pre-processing parameters
        rate_hz = 10
        Mag = 6/8
        #gauss_filt_size = 50*Mag # standard deviation of the spatial Gaussian filter in pixels
        #num_median_approx = 1000 # number of frames used to caluclate median and median-based standard deviation
        gauss_filt_size = settings.Params_pre['gauss_filt_size']
        num_median_approx = settings.Params_pre['num_median_approx']
        filename_TF_template = os.getcwd() + '/YST_spike_tempolate.h5' # File name storing the temporal filter kernel
        
        """
        h5f = h5py.File(filename_TF_template,'r')
        Poisson_filt = np.array(h5f['filter_tempolate']).squeeze().astype('float32')
        h5f.close()
        Poisson_filt = Poisson_filt[Poisson_filt>np.exp(-1)] # temporal filter kernel
        Poisson_filt = Poisson_filt/Poisson_filt.sum()
        """

        Poisson_filt = settings.Params_pre['Poisson_filt']

        # %% Set processing options
        useSF=settings.Params_pre['useSF'] # True if spatial filtering is used in pre-processing.
        useTF=settings.Params_pre['useTF'] # True if temporal filtering is used in pre-processing.
        useSNR=settings.Params_pre['useSNR'] # True if pixel-by-pixel SNR normalization filtering is used in pre-processing.
        med_subtract=settings.Params_pre['med_subtract'] # True if the spatial median of every frame is subtracted before temporal filtering.
            # Can only be used when spatial filtering is not used. 
        prealloc=settings.Params_pre['prealloc'] # True if pre-allocate memory space for large variables in pre-processing. 
                # Achieve faster speed at the cost of higher memory occupation.
        batch_size_eval = int(settings.Params_pre['BATCH_SIZE']) # batch size in CNN inference
        useWT=settings.Params_pre['useWT'] # True if using additional watershed
        display=settings.Params_pre['display'] # True if display information about running time 
            # dictionary of pre-processing parameters
        
        
        """useSF=False # True if spatial filtering is used in pre-processing.
        useTF=True # True if temporal filtering is used in pre-processing.
        useSNR=True # True if pixel-by-pixel SNR normalization filtering is used in pre-processing.
        med_subtract=False # True if the spatial median of every frame is subtracted before temporal filtering.
            # Can only be used when spatial filtering is not used. 
        prealloc=True # True if pre-allocate memory space for large variables in pre-processing. 
                # Achieve faster speed at the cost of higher memory occupation.
        batch_size_eval = 200 # batch size in CNN inference
        useWT=False # True if using additional watershed
        display=True # True if display information about running time """
        
        self.Params_pre = {'gauss_filt_size':gauss_filt_size, 'num_median_approx':num_median_approx, 
            'Poisson_filt': Poisson_filt}
        
        p = mp.Pool()

        #Set the Params_post variable to whatever is entered into text boxes
        self.Params_post['minArea'] = float(self.minAreaVal.text())
        self.Params_post['avgArea'] = float(self.avrgAreaVal.text())
        self.Params_post['thresh_pmap'] = int(self.threshpmapVal.text())
        self.Params_post['thresh_mask'] = float(self.threshmaskVal.text())
        self.Params_post['thresh_COM0'] = float(self.threshcom0Val.text())
        self.Params_post['thresh_COM'] = float(self.threshcomVal.text())
        self.Params_post['thresh_IOU'] = float(self.threshiouVal.text())
        self.Params_post['thresh_consume'] = float(self.threshconsumeVal.text())
        self.Params_post['cons'] = int(self.consVal.text())

        print("The post-processing parameters:", self.Params_post)
        Exp_ID = str(settings.myList['video_name'])
        print(Exp_ID)

        print("self.fileName_CNN is:", self.filename_CNN)
        
        print("Free GPU Memory:", get_gpu_memory(), " MB")

        
        Masks, Masks_2, times_active, time_total, time_frame = suns_batch(
            self.dir_video, Exp_ID, self.filename_CNN, self.Params_pre, self.Params_post, batch_size_eval, \
            useSF=useSF, useTF=useTF, useSNR=useSNR, med_subtract=med_subtract, \
            useWT=useWT, prealloc=prealloc, display=display, p=p)
        #savemat(os.path.join(self.dir_output, 'Output_Masks_{}.mat'.format(Exp_ID)), \
            #{'Masks':Masks, 'times_active':times_active}, do_compression=True)
        
        print(type(self.Params_post['minArea']))
        print(type(self.Params_post['avgArea']))
        print(type(self.Params_post['thresh_pmap']))
        print(type(self.Params_post['thresh_mask']))
        print(type(self.Params_post['thresh_COM0']))
        print(type(self.Params_post['thresh_COM']))
        print(type(self.Params_post['thresh_IOU']))
        print(type(self.Params_post['thresh_consume']))
        print(type(self.Params_post['cons']))

        """
        filename, _ = QFileDialog.getSaveFileName(self, "Save output mask file", "", "MATLAB Data (*.mat)")
        
        maskSaveComponents = filename.split('/')
        
        maskSave = maskSaveComponents[-1].rsplit('.', -1)  #Obtain actual file name
        print(maskSaveComponents[0:-2])
        print(maskSave[0])
        if filename:
            print(filename)
            print(_)
        maskSavePath = '/'.join(maskSaveComponents[0:-1])
        """
        maskSavePath = settings.myList['SUNS_path'] + '/demo/data/noSF/output_masks'
        savemat(os.path.join(maskSavePath, self.saveFileName.text() + '.mat'), \
            {'Masks':Masks, 'times_active':times_active}, do_compression=True)

        gen_Message = QMessageBox()
        gen_Message.setWindowTitle("SUNS GUI")
        gen_Message.setText("GT Mask Predictions have been generated and saved.")
        gen_Message.setIcon(QMessageBox.Information)
        x = gen_Message.exec_()

        

        print("Free GPU Memory:", get_gpu_memory(), " MB")
        #------------------
        """import tensorflow as tf
        gpu_devices = tf.compat.v1.config.experimental.list_physical_devices('GPU')
        if gpu_devices:
            tf.compat.v1.config.experimental.get_memory_usage('GPU:0')"""
        



        
        
        
        
class Temp_Unmix(QMainWindow):
    def __init__(self, parent):
        super(Temp_Unmix, self).__init__(parent)
        self.parent = parent
        self.setWindowTitle("SUNS GUI: Temporal Unmixing")
        self.setGeometry(3130, 500, 600, 800) 
        self.setFixedSize(600, 800)
 
        widget = QWidget()

        self.tempUnmixButton = QPushButton('Temporal Unmixing')
        self.tempUnmixButton.setEnabled(True)
        self.tempUnmixButton.clicked.connect(self.temp_unmix_start)
        self.tempUnmixButton.setFixedWidth(500) # originally 320
        self.tempUnmixButton.setFixedHeight(100)

        myFont= QFont()
        myFont.setBold(True)

        self.unmixLabel = QLabel("Temporal Unmixing")
        self.unmixLabel.setFont(myFont)

        self.listAlphaLabel = QLabel("list_alpha:")
        #self.listAlphaLabel.setFixedWidth(150)
        self.listAlpha = QLineEdit('1')
        #self.minAreaVal.setMaximumWidth(240)
        self.listAlpha.setFixedWidth(100)
        #self.minAreaVal.returnPressed.connect(self.setSNR)

        self.multiAlpha = QCheckBox("multi_alpha")
        self.multiAlpha.setChecked(True)
        #self.multiAlpha.setFixedWidth(150)

        self.QclipLabel = QLabel("Qclip:")
        self.Qclip = QLineEdit('0')
        #self.minAreaVal.setMaximumWidth(240)
        self.Qclip.setFixedWidth(100)
        #self.minAreaVal.returnPressed.connect(self.setSNR)

        self.thpertminLabel = QLabel("th_pertmin:")
        self.thpertmin = QLineEdit('1')
        #self.minAreaVal.setMaximumWidth(240)
        self.thpertmin.setFixedWidth(100)
        #self.minAreaVal.returnPressed.connect(self.setSNR)

        self.epsilonLabel = QLabel("Epsilon:")
        self.epsilon = QLineEdit('0')
        #self.minAreaVal.setMaximumWidth(240)
        self.epsilon.setFixedWidth(100)
        #self.minAreaVal.returnPressed.connect(self.setSNR)

        self.thresidualLabel = QLabel("th_residual:")
        self.thresidual = QLineEdit('0')
        #self.minAreaVal.setMaximumWidth(240)
        self.thresidual.setFixedWidth(100)
        #self.minAreaVal.returnPressed.connect(self.setSNR)

        self.nbinLabel = QLabel("nbin:")
        self.nbin = QLineEdit('1')
        #self.minAreaVal.setMaximumWidth(240)
        self.nbin.setFixedWidth(100)
        #self.minAreaVal.returnPressed.connect(self.setSNR)

        self.binOptionDown = QRadioButton('Downsample')
        self.binOptionSum = QRadioButton('Sum')
        self.binOptionMean = QRadioButton('Mean') 
        self.binOptionDown.setChecked(True) 
        """
        if (self.nbin.text() == '1'):
            self.binOptionDown.setEnabled(False)??
        """
        self.flexibleAlpha = QCheckBox("flexible_alpha")
        self.flexibleAlpha.setChecked(True)


        self.layout = QGridLayout() 
        widget.setLayout(self.layout)

        self.Vlayout0 = QVBoxLayout()
        self.layout.addLayout(self.Vlayout0, 0,0)

        self.Hlayout0 = QHBoxLayout()
        self.Hlayout1 = QHBoxLayout()
        self.Hlayout2 = QHBoxLayout()
        self.Hlayout3 = QHBoxLayout()
        self.Hlayout4 = QHBoxLayout()
        self.Hlayout5 = QHBoxLayout()
        self.Hlayout6 = QHBoxLayout()
        self.Hlayout7 = QHBoxLayout()
        self.Hlayout8 = QHBoxLayout()
        self.Hlayout9 = QHBoxLayout()
        self.Hlayout10 = QHBoxLayout()
        self.Hlayout11 = QHBoxLayout()
        self.Hlayout12 = QHBoxLayout()

        self.Vlayout0.addLayout(self.Hlayout0)
        self.Vlayout0.addLayout(self.Hlayout1)
        self.Vlayout0.addLayout(self.Hlayout2)
        self.Vlayout0.addLayout(self.Hlayout3)
        self.Vlayout0.addLayout(self.Hlayout4)
        self.Vlayout0.addLayout(self.Hlayout5)
        self.Vlayout0.addLayout(self.Hlayout6)
        self.Vlayout0.addLayout(self.Hlayout7)
        self.Vlayout0.addLayout(self.Hlayout8)
        self.Vlayout0.addLayout(self.Hlayout9)
        self.Vlayout0.addLayout(self.Hlayout10)
        self.Vlayout0.addLayout(self.Hlayout11)
        self.Vlayout0.addLayout(self.Hlayout12)

        self.Vlayout0.addStretch()  #Aligns them to the top

        self.Hlayout0.addWidget(self.unmixLabel, alignment = (Qt.AlignmentFlag.AlignCenter))
        self.Hlayout1.addWidget(self.listAlphaLabel, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout1.addWidget(self.listAlpha, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout2.addWidget(self.multiAlpha, alignment = (Qt.AlignmentFlag.AlignCenter))
        self.Hlayout3.addWidget(self.QclipLabel, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout3.addWidget(self.Qclip, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout4.addWidget(self.thpertminLabel, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout4.addWidget(self.thpertmin, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout5.addWidget(self.epsilonLabel, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout5.addWidget(self.epsilon, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout6.addWidget(self.thresidualLabel, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout6.addWidget(self.thresidual, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout7.addWidget(self.nbinLabel, alignment = (Qt.AlignmentFlag.AlignRight))
        self.Hlayout7.addWidget(self.nbin, alignment = (Qt.AlignmentFlag.AlignLeft))
        self.Hlayout8.addWidget(self.binOptionDown, alignment = (Qt.AlignmentFlag.AlignCenter))
        self.Hlayout9.addWidget(self.binOptionSum, alignment = (Qt.AlignmentFlag.AlignCenter))
        self.Hlayout10.addWidget(self.binOptionMean, alignment = (Qt.AlignmentFlag.AlignCenter))
        self.Hlayout11.addWidget(self.flexibleAlpha, alignment = (Qt.AlignmentFlag.AlignCenter))
        self.Hlayout12.addWidget(self.tempUnmixButton, alignment = (Qt.AlignmentFlag.AlignCenter))

        self.setCentralWidget(widget)


        self.show()

    def temp_unmix_start(self):
        self.unmixVideo = settings.myList['video_name'] 
        print("The video being temporally unmixed is: ", self.unmixVideo)
        
        AlphaText = self.listAlpha.text().split(',')

        AlphaList = []
        for alphaVal in AlphaText:
            AlphaList.append(float(alphaVal))
        print(AlphaList)

        
        settings.Params_unmix['list_alpha'] = AlphaList
        settings.Params_unmix['multi_alpha'] = True if self.multiAlpha.isChecked()==True else False
        settings.Params_unmix['Qclip'] = int(self.Qclip.text())
        settings.Params_unmix['th_pertmin'] = int(self.thpertmin.text())
        settings.Params_unmix['epsilon'] = int(self.epsilon.text())
        settings.Params_unmix['th_residual'] = int(self.thresidual.text())
        settings.Params_unmix['nbin'] = int(self.nbin.text())
        if (self.binOptionDown.isChecked() == True):
            settings.Params_unmix['bin_option'] = 'downsample'
        elif (self.binOptionMean.isChecked() == True):
            settings.Params_unmix['bin_option'] = 'down'
        elif (self.binOptionSum.isChecked() == True):
            settings.Params_unmix['bin_option'] = 'sum' 
        settings.Params_unmix['flexible_alpha'] = True if self.flexibleAlpha.isChecked()==True else False
        
        print("Params_unmix:", settings.Params_unmix)

        #Edit the FinalMasks to be correct format for TunCat
        print("Generating corresponding FinalMasks...")
        FinalMasks = scipy.io.loadmat(settings.myList['mask_path'])
        Masks = FinalMasks['Masks'].transpose(2,1,0)
        print(Masks.shape)
        scipy.io.savemat(settings.myList['TUN_path'] + '/data/FinalMasks_' + settings.myList['video_name'] + '.mat', \
            {'FinalMasks':Masks.astype(bool)}, do_compression=True)
        print("FinalMasks Generated")
        
        
        #RUN TunCat
        os.chdir(settings.myList['TUN_path'])
        #WILL NEED TO EDIT THIS IN THE FUTURE
        with open(settings.myList['TUN_path'] + '/demo_TUnCaT_GUI.py') as f:
            exec(f.read())

        unmix_Message = QMessageBox()
        unmix_Message.setWindowTitle("SUNS GUI")
        unmix_Message.setText("Unmixed traces have been generated")
        unmix_Message.setIcon(QMessageBox.Information)
        x = unmix_Message.exec_()

        self.parent.display_traces()
        #Automatically displays the unmixed traces of first three neurons
        

if __name__ == '__main__':
    import sys
    try:
        from PyQt5.QtWidgets import QApplication
    except ImportError:
        try:
            from PyQt4.QtGui import QApplication
        except ImportError:
            raise ImportError("ImageViewerQt: Requires PyQt5 or PyQt4.")
    print('SUNS GUI: Using Qt ' + QT_VERSION_STR)

    # Create the application.
    app = QApplication(sys.argv)
           
    import subprocess as sp
    def get_gpu_memory():
        command = "nvidia-smi --query-gpu=memory.free --format=csv"
        memory_free_info = sp.check_output(command.split()).decode('ascii').split('\n')[:-1][1:]
        memory_free_values = [int(x.split()[0]) for i, x in enumerate(memory_free_info)]
        return memory_free_values

    # Create a numpy stack viewer and load an image stack file to display.
    """
    videoLoader = Main()
    videoLoader.show()
    """

    #-------------------- This needs to go into function that calls the VideoPlayer in the Main class. 
    
    stackViewer = VideoPlayer()
    #stackViewer.load_data() #Pops up the file dialog
    stackViewer.preOn = False
    #stackViewer.updateData() #Immediately starts playing
    
    #-----------------------------------
    
    # Show viewer and run application.
    
    sys.exit(app.exec_())








