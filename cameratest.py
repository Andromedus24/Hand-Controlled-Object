import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import cv2
import mediapipe as mp
import math
import numpy as np
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import time
import objloader

# Configuration
TOUCH_THRESHOLD = 0.07
FRAME_WIDTH = 640
FRAME_HEIGHT = 640
ROTATION_SENSITIVITY = 0.5
HOLD_THRESHOLD = 0.3
MODEL_SCALE = 0.05  # Adjust based on your model size
INITIAL_Z = -3     # Bring model closer
BRAIN_Y_OFFSET = -0.1  # Adjust vertical position

class HologramState:
    def __init__(self):
        self.scale = 1.0
        self.rotation = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.last_hands_dist = None
        self.active_rotation = False
        self.last_hand_pos = None
        self.last_release_time = 0

h_state = HologramState()
# C:\\Users\\Krish\\Documents\\Python\\Projects\\HandGestureDetector\\uploads_files_3862208_Cube.obj
# C:\\Users\\Krish\\Documents\\Python\\Projects\\HandGestureDetector\\uploads_files_4417378_Brain.obj
# C:\\Users\\Krish\\Documents\\Python\\Projects\\HandGestureDetector\\uploads_files_721731_body1.obj
# Load brain model
def load_brain_model():
    model_path = os.path.join("models", "C:\\Users\\Krish\\Documents\\Python\\Projects\\HandGestureDetector\\uploads_files_4417378_Brain.obj")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Brain model not found at {model_path}")
    
    model = objloader.OBJ(model_path, swapyz=True)
    
    # Calculate model dimensions for auto-scaling
    vertices = np.array(model.vertices)
    min_coords = np.min(vertices, axis=0)
    max_coords = np.max(vertices, axis=0)
    model_size = np.max(max_coords - min_coords)
    
    # Auto-scale to fit view
    global MODEL_SCALE
    MODEL_SCALE = 1.0 / model_size  # Adjust 2.0 to control relative size
    
    return model

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Pygame/OpenGL setup
pygame.init()
display = (800, 600)
screen = pygame.display.set_mode(display, DOUBLEBUF|OPENGL)

# Initialize OpenGL settings
glEnable(GL_DEPTH_TEST)
glEnable(GL_LIGHTING)
glEnable(GL_LIGHT0)
glEnable(GL_COLOR_MATERIAL)
glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

#New
glShadeModel(GL_SMOOTH)
glEnable(GL_NORMALIZE)
glLightfv(GL_LIGHT0, GL_POSITION,  (0, 2, 2, 1))  # Brighter light
glLightfv(GL_LIGHT0, GL_DIFFUSE, (1.0, 1.0, 1.0, 1.0))
glLightfv(GL_LIGHT0, GL_SPECULAR, (1.0, 1.0, 1.0, 1.0))

# Set up lighting
glLightfv(GL_LIGHT0, GL_POSITION,  (0, 1, 1, 0))
glLightfv(GL_LIGHT0, GL_AMBIENT, (0.2, 0.2, 0.2, 1.0))
glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.5, 0.5, 0.5, 1.0))

gluPerspective(45, (display[0]/display[1]), 0.1, 100.0)
glTranslatef(0.0, BRAIN_Y_OFFSET, INITIAL_Z)  # Adjust based on model position

#New

glEnable(GL_LIGHT1)
glLightfv(GL_LIGHT1, GL_POSITION,  (0, -2, 2, 1))
glLightfv(GL_LIGHT1, GL_DIFFUSE, (0.5, 0.5, 0.5, 1.0))

# Load the brain model
brain_model = load_brain_model()

def draw_brain():
    glPushMatrix()
    glScalef(MODEL_SCALE, MODEL_SCALE, MODEL_SCALE)
    glRotatef(-90, 1, 0, 0)  # Maintain orientation adjustment
    brain_model.render()
    glPopMatrix()

def is_touching(hand):
    try:
        thumb = hand.landmark[mp_hands.HandLandmark.THUMB_TIP]
        index = hand.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
        return math.dist([thumb.x, thumb.y], [index.x, index.y]) < TOUCH_THRESHOLD
    except:
        return False

def pixel_coords(landmark):
    return (landmark.x * FRAME_WIDTH, landmark.y * FRAME_HEIGHT)

# Initialize camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

if not cap.isOpened():
    print("ERROR: Camera not accessible")
    exit()

try:
    while True:
        current_time = time.time()
        delta_time = current_time - h_state.last_release_time

        for event in pygame.event.get():
            if event.type == QUIT or (event.type == KEYDOWN and event.key == K_ESCAPE):
                raise SystemExit

        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            valid_hands = [hand for hand in results.multi_hand_landmarks if is_touching(hand)]
            
            # Zoom control
            if len(valid_hands) == 2:
                h1_wrist = pixel_coords(valid_hands[0].landmark[mp_hands.HandLandmark.WRIST])
                h2_wrist = pixel_coords(valid_hands[1].landmark[mp_hands.HandLandmark.WRIST])
                current_dist = math.dist(h1_wrist, h2_wrist)
                
                if h_state.last_hands_dist:
                    h_state.scale = np.clip(h_state.scale * (current_dist / h_state.last_hands_dist), 0.5, 2.0)
                h_state.last_hands_dist = current_dist

            # Rotation control
            if valid_hands:
                hand = valid_hands[0]
                wrist = pixel_coords(hand.landmark[mp_hands.HandLandmark.WRIST])
                middle = pixel_coords(hand.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_MCP])
                
                if h_state.last_hand_pos is None:
                    h_state.last_hand_pos = wrist
                    h_state.active_rotation = True
                else:
                    dx = wrist[0] - h_state.last_hand_pos[0]
                    dy = wrist[1] - h_state.last_hand_pos[1]
                    
                    h_state.rotation[0] += dy * ROTATION_SENSITIVITY  # Pitch
                    h_state.rotation[1] += dx * ROTATION_SENSITIVITY  # Yaw
                    
                    hand_vector = (middle[0] - wrist[0], middle[1] - wrist[1])
                    h_state.rotation[2] = math.degrees(math.atan2(-hand_vector[1], hand_vector[0]))
                    
                    h_state.last_hand_pos = wrist
                    h_state.last_release_time = current_time

        else:
            if h_state.active_rotation and (current_time - h_state.last_release_time > HOLD_THRESHOLD):
                h_state.last_hand_pos = None
                h_state.active_rotation = False

        # Update OpenGL view
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        gluPerspective(45, (display[0]/display[1]), 0.1, 100.0)
        
        # Set material properties for realistic rendering
        glMaterialfv(GL_FRONT, GL_AMBIENT, (0.2, 0.2, 0.2, 1.0))
        glMaterialfv(GL_FRONT, GL_DIFFUSE, (0.8, 0.7, 0.6, 1.0))
        glMaterialfv(GL_FRONT, GL_SPECULAR, (0.5, 0.5, 0.5, 1.0))
        glMaterialfv(GL_FRONT, GL_SHININESS, 50.0)
        glColor3f(0.8, 0.7, 0.6)  # Brain-like color
        
        # Apply transformations
        glTranslatef(0.0, BRAIN_Y_OFFSET, INITIAL_Z)  # Reset position
        glRotatef(h_state.rotation[0] % 360, 1, 0, 0)
        glRotatef(h_state.rotation[1] % 360, 0, 1, 0)
        glRotatef(h_state.rotation[2] % 360, 0, 0, 1)
        glScalef(h_state.scale, h_state.scale, h_state.scale)
        
        draw_brain()
        pygame.display.flip()
        pygame.time.wait(10)

except SystemExit:
    pass
except Exception as e:
    print(f"ERROR: {str(e)}")
finally:
    cap.release()
    pygame.quit()
    cv2.destroyAllWindows() 