# Broadcast by every robot's behaviour tree on /team/robot_state (~2 Hz).
# All positions are in the shared global frame (header.frame_id, "map").
std_msgs/Header header
string robot_id
string mode                    # INIT WAITING SWEEPING EXPLORING VISUAL_SEARCH LOOKING_AROUND UNSTICKING NO_TARGETS APPROACHING_VICTIM CONFIRMING AT_VICTIM DONE
bool ready                     # map, pose and Nav2 available
geometry_msgs/Pose2D pose
bool has_goal
geometry_msgs/Point goal       # current navigation goal (used for exploration coordination / slot deconfliction)
bool victim_known
geometry_msgs/Point victim     # this robot's fused victim estimate
bool at_victim
bool victim_confirmed          # this robot's own camera re-detected the victim at the reported location
