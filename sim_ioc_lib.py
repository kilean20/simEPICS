import os
import asyncio
import threading
import zlib
import time
import numpy as np
from caproto.server import PVGroup, pvproperty
from caproto.asyncio.server import start_server

os.environ['EPICS_CA_ADDR_LIST'] = '127.0.0.1'
os.environ['EPICS_CA_AUTO_ADDR_LIST'] = 'NO'

# -----------------------
# Random Neural Net f(x)
# -----------------------
class RandomNN:
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 16, depth: int = 2, seed: int = 0):
        rng = np.random.default_rng(seed)
        dims = [in_dim] + [hidden] * depth + [out_dim]
        self.weights = [(rng.normal(0, 0.5, (d1, d0)), rng.normal(0, 0.5, (d1,))) 
                        for d0, d1 in zip(dims[:-1], dims[1:])]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        z = x.astype(np.float64, copy=False)
        for W, b in self.weights:
            z = np.sin(W @ z + b)
        return z

# -----------------------
# Dynamic IOC Factory
# -----------------------
def create_interactive_ioc(input_pv_info, output_pv_info, seed=0):
    attrs = {}
    
    # Simple shared dictionary for targets within this closure
    targets = {cset: 0.0 for cset in input_pv_info.keys()}
    
    # Helper to build the CSET and RD pairs
    for cset_name, config in input_pv_info.items():
        config = config or {}
        ramp_rate = config.get('ramping_rate', 10.0)
        
        # Determine Readback Name
        if 'rd' in config:
            rd_name = config['rd']
        elif ":I_CSET" in cset_name:
            rd_name = cset_name.replace(":I_CSET", ":I_RD")
        else:
            rd_name = f"{cset_name}:I_RD"

        # 1. Setup CSET property
        cset_prop = pvproperty(value=0.0, record="ao", name=cset_name)
        
        # Define and attach the putter
        def make_putter(name):
            async def putter(self, instance, value):
                targets[name] = float(value)
                return value
            return putter
        
        attrs[cset_name] = cset_prop.putter(make_putter(cset_name))

        # 2. Setup RD property
        rd_prop = pvproperty(value=0.0, read_only=True, record="ai", name=rd_name)

        # Define and attach the ramping startup
        def make_rd_startup(c_name, r_rate, s_val):
            async def rd_ramp(self, instance, async_lib):
                prefix_hash = zlib.adler32(instance.pvname.encode())
                rng = np.random.default_rng((s_val + prefix_hash) & 0xFFFFFFFF)
                dt = 0.05
                while True:
                    cur = float(instance.value)
                    max_step = r_rate * dt
                    step = np.clip(targets[c_name] - cur, -max_step, max_step)
                    noise = rng.normal(0, 0.001)
                    await instance.write(value=cur + step + noise)
                    await async_lib.library.sleep(dt)
            return rd_ramp

        attrs[rd_name] = rd_prop.startup(make_rd_startup(cset_name, ramp_rate, seed))

    # 3. Setup Monitor Outputs
    for name in output_pv_info.keys():
        attrs[name] = pvproperty(value=0.0, read_only=True, record="ai", name=name)

    # 4. Main Simulation Loop (Neural Net)
    async def main_loop(self, instance, async_lib):
        input_rd_names = []
        for cset_name, config in input_pv_info.items():
            if config and 'rd' in config:
                input_rd_names.append(config['rd'])
            elif ":I_CSET" in cset_name:
                input_rd_names.append(cset_name.replace(":I_CSET", ":I_RD"))
            else:
                input_rd_names.append(f"{cset_name}:I_RD")
        
        output_names = list(output_pv_info.keys())
        
        while True:
            try:
                # Read current state of readback PVs
                x = np.array([getattr(self, name).value for name in input_rd_names])
                y_raw = self.nn(x)
                
                for i, name in enumerate(output_names):
                    val = float(y_raw[i])
                    config = output_pv_info[name]
                    if config and 'min' in config and 'max' in config:
                        y_scaled = config['min'] + (val + 1) * 0.5 * (config['max'] - config['min'])
                    else:
                        y_scaled = val
                    y_noisy = y_scaled + self.rng.normal(0, 0.005)
                    await getattr(self, name).write(value=y_noisy)
            except Exception as e:
                print(f"NN Loop Error: {e}")
            await async_lib.library.sleep(0.1)

    # Attach the NN loop to the first output PV
    first_out = next(iter(output_pv_info.keys()))
    attrs[first_out] = attrs[first_out].startup(main_loop)

    # 5. Define Dynamic Class
    def __init__(self, *args, **kwargs):
        kwargs['prefix'] = ""
        super(DynamicSimIOC, self).__init__(*args, **kwargs)
        self.nn = RandomNN(len(input_pv_info), len(output_pv_info), seed=seed)
        self.rng = np.random.default_rng(seed + 1)

    attrs['__init__'] = __init__
    DynamicSimIOC = type("DynamicSimIOC", (PVGroup,), attrs)
    return DynamicSimIOC()

# -----------------------
# Background Runner
# -----------------------
# def run_ioc_background(ioc):
    # def _run():
        # loop = asyncio.new_event_loop()
        # asyncio.set_event_loop(loop)
        # coro = start_server(ioc.pvdb, interfaces=['0.0.0.0'])
        # try:
            # loop.run_until_complete(coro)
            # loop.run_forever()
        # except Exception as e:
            # print(f"Background IOC Server Error: {e}")
        # finally:
            # loop.close()

    # thread = threading.Thread(target=_run, daemon=True)
    # thread.start()
    # time.sleep(1.0) 
    # return thread
    
    
# --- Updated Background Runner in sim_ioc_lib.py ---
def run_ioc_background(ioc):
    # We create the loop here so we can return it to the user
    loop = asyncio.new_event_loop()

    def _run():
        asyncio.set_event_loop(loop)
        # start_server returns a 'Server' object or runner
        coro = start_server(ioc.pvdb, interfaces=['0.0.0.0'])
        
        # This task runs the actual EPICS server
        server_task = loop.create_task(coro)
        
        try:
            loop.run_forever()
        except Exception as e:
            print(f"Background IOC Server Error: {e}")
        finally:
            # 1. Capture and cancel all tasks
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            
            # 2. Allow a small window for tasks to handle CancelledError
            # and for the network selector to release sockets
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            
            # 3. Windows-specific: let the loop breathe before closing
            loop.run_until_complete(asyncio.sleep(0.1))
            
            # 4. Final teardown
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()
            print("IOC Loop Closed.")
    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    time.sleep(1.0) 
    return loop, thread # Return the loop so you can stop it later