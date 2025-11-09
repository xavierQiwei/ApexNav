
import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image, LaserScan, PointCloud2
from cv_bridge import CvBridge


class RealSensorInterface:
    """Interface for real robot sensors"""
    
    def __init__(self):
        self.bridge = CvBridge()
        self.camera_initialized = False
        self.lidar_initialized = False
        
        self._initialize_sensors()
        
    def _initialize_sensors(self):
        """Initialize real sensors"""
        try:
            # Initialize camera
            rospy.loginfo("Initializing camera...")
            self.camera_initialized = True
            
            # Initialize LiDAR
            rospy.loginfo("Initializing LiDAR...")
            self.lidar_initialized = True
            
        except Exception as e:
            rospy.logerr(f"Sensor initialization failed: {e}")
            
    def get_rgb_image(self):
        """Get RGB image from real camera"""
        try:
            # Subscribe to real camera topic
            msg = rospy.wait_for_message('/camera/rgb/image_raw', Image, timeout=2.0)
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            return cv_image
        except rospy.ROSException:
            rospy.logwarn("No RGB image received")
            return None
            
    def get_depth_image(self):
        """Get depth image from real camera"""
        try:
            msg = rospy.wait_for_message('/camera/depth/image_raw', Image, timeout=2.0)
            cv_image = self.bridge.imgmsg_to_cv2(msg, "32FC1")
            return cv_image
        except rospy.ROSException:
            rospy.logwarn("No depth image received")
            return None
            
    def get_laser_scan(self):
        """Get laser scan data from real LiDAR"""
        try:
            msg = rospy.wait_for_message('/scan', LaserScan, timeout=2.0)
            return msg
        except rospy.ROSException:
            rospy.logwarn("No laser scan received")
            return None
            
    def get_odometry(self):
        """Get robot odometry data"""
        try:
            msg = rospy.wait_for_message('/odom', PoseStamped, timeout=2.0)
            return msg
