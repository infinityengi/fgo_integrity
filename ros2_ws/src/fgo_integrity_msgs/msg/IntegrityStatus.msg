std_msgs/Header header
uint8 STATE_NOMINAL=0
uint8 STATE_ALERT=1
uint8 STATE_EXCLUDING=2
uint8 STATE_UNAVAILABLE=3
uint8 STATE_RECOVERY=4

uint8 state
float64 chi2_stat
float64 chi2_threshold
uint16 n_sats_used
uint16[] excluded_keys
float64[] ss_test_ratio
float64 p_nm
bool available
