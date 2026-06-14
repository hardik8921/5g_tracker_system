import requests
import time
import math

SERVER="http://localhost:5001"

t=0

while True:

    r1=int(-58+7*math.sin(t))
    r2=int(-60+8*math.cos(t*0.8))
    r3=-82+6*math.sin(t*0.6)
    r4=int(-55+5*math.cos(t))

    vals=[r1,r2,r3,r4]

    print(vals)

    for i,rssi in enumerate(vals,start=1):

        requests.post(
            f"{SERVER}/rssi",
            json={
                "anchor":i,
                "rssi":rssi
            }
        )

    t+=0.25
    time.sleep(1)