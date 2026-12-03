# One confirmed camera detection (N consecutive frames), from victim_detector.
std_msgs/Header header         # stamp: image stamp, frame_id: global map frame
geometry_msgs/Point location   # estimated position of the person's feet, z = 0
float32 range                  # camera-to-person horizontal distance (m)
float32 score                  # YOLOX person score
uint32 consecutive_frames
geometry_msgs/Point camera     # camera position (map frame) when detected
float32 range_sigma            # 1-sigma range error (m): large along the line of sight
float32 bearing_sigma          # 1-sigma bearing error (rad): small
