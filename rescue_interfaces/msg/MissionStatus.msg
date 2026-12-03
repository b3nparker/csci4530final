# Published (latched) by mission_monitor on /mission/status.
std_msgs/Header header
string state                   # WAITING RUNNING SUCCEEDED TIMED_OUT
builtin_interfaces/Time start_time
float64 elapsed                # s since start (sim time)
float64 time_to_find           # s, -1 until the first victim report
float64 time_to_success        # s, -1 until both robots are within success_radius
string found_by
string[] robot_ids
float32[] distances_to_victim  # m, ground truth when available
bool[] robots_confirmed
