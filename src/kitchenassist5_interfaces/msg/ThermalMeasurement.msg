# Thermal measurement produced by the virtual MLX90614ACC IR sensor node
std_msgs/Header header      # stamp: /clock, frame_id: thermal_sensor_link
float64 temperature         # Measured temperature in Celsius; NaN when invalid
float64 variance            # Analytical temperature variance (degC^2); -1.0 when invalid
bool valid                  # True when measurement is valid within d_max and sensor range
string target_id            # Dominant object ID, "mixed" if dominance < threshold, "" if invalid
float64 dominance           # Dominant object FOV weight fraction in [0, 1]; 0.0 when invalid
