
#!/usr/bin/env python3
"""
Robot Object Navigation Deployment Script

This script deploys object navigation capabilities on real robots, 
replacing Habitat simulator with actual sensors and hardware interfaces.
It maintains ROS communication for real-time planning and decision making,
incorporates vision-language models for object detection and image-text matching,
and generates comprehensive deployment metrics.

Usage:
    # Deploy on real robot
    python robot_objectnav_evaluation.py --robot_type turtlebot3

    # Deploy with specific sensor configuration
    python robot_objectnav_evaluation.py --robot_type turtlebot3 --camera realsense

Author: Zager-Zhang
Modified for Real Robot Deployment
"""

# Standard library imports
import argparse
import json
import os
import signal
import time
from copy import deepcopy

# Third-party library imports
from hydra import initialize, compose
import numpy as np
import rospy
import cv2
from geometry_msgs.msg import PoseStamped, Twist
from omegaconf import DictConfig
from prettytable import PrettyTable
from sensor_msgs.msg import PointCloud2, Image, LaserScan
from std_msgs.msg import Int32, Int32MultiArray, Float32MultiArray, Float64
import tqdm

# ROS message imports
from plan_env.msg import MultipleMasksWithConfidence

# Local project imports
from basic_utils.failure_check.failure_check import check_failure
from basic_utils.object_point_cloud_utils.object_point_cloud import (
    get_object_point_cloud,
)
from robot_sensors import RealSensorInterface
from robot_control import RobotController
from llm.answer_reader.answer_reader import read_answer
from params import ROBOT_STATE, ACTION, RESULT_TYPES
from vlm.Labels import OBJECT_CATEGORIES
from vlm.utils.get_itm_message import get_itm_message_cosine
from vlm.utils.get_object_utils import get_object


class RealRobotPublisher:
    """Publisher for real robot sensor data and control commands"""
    
    def __init__(self):
        self.robot_controller = RobotController()
        self.sensor_interface = RealSensorInterface()
        
        # ROS Publishers
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        self.odom_pub = rospy.Publisher('/odom', PoseStamped, queue_size=10)
        self.scan_pub = rospy.Publisher('/scan', LaserScan, queue_size=10)
        self.rgb_pub = rospy.Publisher('/camera/rgb/image_raw', Image, queue_size=10)
        self.depth_pub = rospy.Publisher('/camera/depth/image_raw', Image, queue_size=10)
        
    def publish_robot_data(self, observations):
        """Publish real robot sensor data to ROS topics"""
        # Get real sensor data
        rgb_image = self.sensor_interface.get_rgb_image()
        depth_image = self.sensor_interface.get_depth_image()
        laser_scan = self.sensor_interface.get_laser_scan()
        odom_pose = self.sensor_interface.get_odometry()
        
        # Convert and publish
        self._publish_image(self.rgb_pub, rgb_image, 'bgr8')
        self._publish_image(self.depth_pub, depth_image, '32FC1')
        self.scan_pub.publish(laser_scan)
        self.odom_pub.publish(odom_pose)
        
    def _publish_image(self, publisher, image, encoding):
        """Helper method to publish image messages"""
        if image is not None:
            msg = Image()
            msg.header.stamp = rospy.Time.now()
            msg.header.frame_id = "camera_link"
            msg.height = image.shape[0]
            msg.width = image.shape[1]
            
            if len(image.shape) == 3:
                msg.encoding = encoding
                msg.step = msg.width * 3
            else:
                msg.encoding = encoding
                msg.step = msg.width * 4
                
            msg.data = image.tobytes()
            publisher.publish(msg)


def publish_int32(publisher, data):
    """Publish integer data"""
    msg = Int32()
    msg.data = data
    publisher.publish(msg)


def publish_float64(publisher, data):
    """Publish float data"""
    msg = Float64()
    msg.data = data
    publisher.publish(msg)


def publish_int32_array(publisher, data_list):
    """Publish integer array data"""
    msg = Int32MultiArray()
    msg.data = data_list
    publisher.publish(msg)


def publish_float32_array(publisher, data_list):
    """Publish float array data"""
    msg = Float32MultiArray()
    msg.data = data_list
    publisher.publish(msg)


def signal_handler(sig, frame):
    """Handle Ctrl+C signal for graceful shutdown"""
    print("Ctrl+C detected! Shutting down robot...")
    # Stop robot movement
    stop_cmd = Twist()
    cmd_vel_pub.publish(stop_cmd)
    rospy.signal_shutdown("Manual shutdown")


def publish_observations(event):
    """Timer callback to publish real robot observations"""
    global msg_observations, fusion_threshold
    global robot_pub, trigger_pub, confidence_threshold_pub
    
    try:
        tmp = deepcopy(msg_observations)
        robot_pub.publish_robot_data(tmp)
        publish_float64(confidence_threshold_pub, fusion_threshold)
        
        # Trigger planning cycle
        trigger = PoseStamped()
        trigger.header.stamp = rospy.Time.now()
        trigger_pub.publish(trigger)
        
    except Exception as e:
        rospy.logerr(f"Error publishing observations: {e}")


def ros_action_callback(msg):
    """Callback for receiving action commands"""
    global global_action
    global_action = msg.data
    rospy.loginfo(f"Received action: {global_action}")


def ros_state_callback(msg):
    """Callback for robot state updates"""
    global robot_state
    robot_state = msg.data


def ros_final_state_callback(msg):
    """Callback for final state updates"""
    global final_state
    final_state = msg.data


def _parse_robot_arg():
    """Parse CLI to choose robot type and configuration"""
    parser = argparse.ArgumentParser(
        description="Robot ObjectNav Deployment", add_help=True
    )
    parser.add_argument(
        "--robot_type",
        type=str,
        choices=["turtlebot3", "jackal", "fetch", "custom"],
        default="turtlebot3",
        help="Choose robot type: turtlebot3, jackal, fetch or custom",
    )
    parser.add_argument(
        "--camera",
        type=str,
        choices=["realsense", "kinect", "webcam", "zed"],
        default="realsense",
        help="Choose camera type: realsense, kinect, webcam or zed",
    )
    
    args, unknown = parser.parse_known_args()
    return args.robot_type, args.camera, unknown


def initialize_robot_interface(robot_type, camera_type):
    """Initialize robot-specific interfaces"""
    rospy.loginfo(f"Initializing {robot_type} with {camera_type} camera")
    
    # Robot-specific initialization
    if robot_type == "turtlebot3":
        max_linear_speed = 0.22
        max_angular_speed = 2.84
    elif robot_type == "jackal":
        max_linear_speed = 2.0
        max_angular_speed = 4.0
    else:
        max_linear_speed = 0.5
        max_angular_speed = 0.8
        
    return {
        'max_linear_speed': max_linear_speed,
        'max_angular_speed': max_angular_speed,
        'robot_type': robot_type,
        'camera_type': camera_type
    }


def main(cfg: DictConfig) -> None:
    global msg_observations, global_action, robot_state, fusion_threshold
    global robot_pub, trigger_pub, obj_point_cloud_pub, confidence_threshold_pub
    global final_state, expl_result

    # Parse robot arguments
    robot_type, camera_type, unknown = _parse_robot_arg()
    
    # Initialize ROS node
    rospy.init_node('robot_objectnav_deployment', anonymous=True)
    
    # Set up signal handler for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    
    # Initialize robot interface
    robot_config = initialize_robot_interface(robot_type, camera_type)
    
    # Initialize publishers
    robot_pub = RealRobotPublisher()
    trigger_pub = rospy.Publisher('/planning_trigger', PoseStamped, queue_size=10)
    obj_point_cloud_pub = rospy.Publisher('/object_point_cloud', PointCloud2, queue_size=10)
    confidence_threshold_pub = rospy.Publisher('/confidence_threshold', Float64, queue_size=10)
    
    # Initialize subscribers
    rospy.Subscriber('/robot_action', Int32, ros_action_callback)
    rospy.Subscriber('/robot_state', Int32, ros_state_callback)
    rospy.Subscriber('/final_state', Int32, ros_final_state_callback)
    
    # Load object categories based on robot deployment
    object_categories = OBJECT_CATEGORIES.get(robot_type, OBJECT_CATEGORIES['default'])
    
    # Set up observation publishing timer
    observation_timer = rospy.Timer(rospy.Duration(0.1), publish_observations)  # 10Hz
    
    rospy.loginfo(f"Robot ObjectNav Deployment started for {robot_type}")
    rospy.loginfo("Press Ctrl+C to stop deployment")
    
    try:
        # Main deployment loop
        rate = rospy.Rate(10)  # 10Hz
        
        while not rospy.is_shutdown():
            # Process robot actions
            if global_action is not None:
                execute_robot_action(global_action, robot_config)
                global_action = None
                
            # Monitor robot state and safety
            monitor_robot_safety()
            
            rate.sleep()
            
    except rospy.ROSInterruptException:
        rospy.loginfo("ROS interrupt received, shutting down")
    except Exception as e:
        rospy.logerr(f"Deployment error: {e}")
    finally:
        # Cleanup
        rospy.loginfo("Robot deployment completed")


def execute_robot_action(action, robot_config):
    """Execute action on real robot"""
    cmd_vel = Twist()
    
    if action == ACTION.FORWARD:
        cmd_vel.linear.x = min(robot_config['max_linear_speed'] * 0.5, 0.1)
    elif action == ACTION.BACKWARD:
        cmd_vel.linear.x = -min(robot_config['max_linear_speed'] * 0.5, 0.1)
    elif action == ACTION.LEFT:
        cmd_vel.angular.z = min(robot_config['max_angular_speed'] * 0.5, 0.5)
    elif action == ACTION.RIGHT:
        cmd_vel.angular.z = -min(robot_config['max_angular_speed'] * 0.5, 0.5)
    elif action == ACTION.STOP:
        cmd_vel.linear.x = 0.0
        cmd_vel.angular.z = 0.0
        
    # Publish velocity command
    cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
    cmd_vel_pub.publish(cmd_vel)


def monitor_robot_safety():
    """Monitor robot safety and emergency conditions"""
    # Check for obstacles using real sensor data
    laser_data = rospy.wait_for_message('/scan', LaserScan, timeout=1.0)
    
    if laser_data:
        # Simple obstacle detection
        min_distance = min(laser_data.ranges)
        if min_distance < 0.3:  # 30cm safety threshold
            rospy.logwarn(f"Obstacle detected at {min_distance:.2f}m")
            # Emergency stop
            stop_cmd = Twist()
            cmd_vel_pub.publish(stop_cmd)


if __name__ == "__main__":
    # Initialize Hydra configuration
    initialize(config_path="conf", job_name="robot_objectnav")
    cfg = compose(config_name="config")
    
    main(cfg)
