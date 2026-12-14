import time
import adafruit_servokit

kit = adafruit_servokit.ServoKit(channels=16)

def move_servo_smooth(servo, initial_pos, final_pos, duration=1.0, steps=100):
    for i in range(steps + 1):
        t = i / steps
        smooth_t = 3 * t**2 - 2 * t**3
        pos = initial_pos + (final_pos - initial_pos) * smooth_t
        kit.servo[servo].angle = pos
        time.sleep(duration / steps)
    return final_pos
    
