uint8 SYS_GPS=0
uint8 SYS_GAL=1
uint8 SYS_BDS=2
uint8 SYS_GLO=3

uint8 sys
uint8 prn
uint8 signal
float64 pseudorange_m
float64 doppler_hz
float32 cn0_dbhz
float32 elevation_rad
float32 azimuth_rad
float32 locktime_s
float32 sigma_pr_m
float32 sigma_dop_mps
float32 p_fault
bool excluded
