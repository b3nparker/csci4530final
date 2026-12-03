# Victim message between robots (topic names follow Assignment 4):
#   /victim_found      the finder's call: "victim here, come and confirm".
#                      Re-sent (cooldown 1 s) until teammates acknowledge via
#                      RobotState.victim_known, and when the estimate improves.
#   /victim_confirmed  the responder's answer, sent once its own camera has
#                      independently detected the victim; carries its own observation.
# Both latched (transient local) so a late subscriber still gets them.
std_msgs/Header header         # frame_id: global map frame
string reporter
geometry_msgs/Point location   # z ignored
float32 observation_range      # camera-to-victim distance of the best observation (m); smaller = more accurate
bool request_assistance        # true on /victim_found, false on /victim_confirmed
float32[3] covariance          # (xx, xy, yy) m^2 of location; all zero = unknown
