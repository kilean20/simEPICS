# EPICS simulator
```
python sim_ioc.py --nx 100 --ny 10 --seed 0 --ramp-rate 10
```

# set up env

### linux:

```
export EPICS_CA_AUTO_ADDR_LIST=NO
export EPICS_CA_ADDR_LIST=127.0.0.1
```

### windows:

```
setx EPICS_CA_AUTO_ADDR_LIST NO
setx EPICS_CA_ADDR_LIST 127.0.0.1
```

after env set-up, re-start the terminal

run the following (leave it running)
```
caproto-repeater
```


