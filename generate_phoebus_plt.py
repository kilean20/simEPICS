import numpy as np
import webbrowser
import os

def generate_phoebus_plt(
    output_filename="sim_study.plt", 
    monitor_groups=None, 
    control_CSETs_groups=None, 
    control_RDs_groups=None,
    auto_open=False
):
    """
    monitor_groups: List of lists. Internal lists share a Y-axis.
    control_CSETs_groups: List of lists of CSET PVs. 
    control_RDs_groups: List of lists of RD PVs.
    """
    
    xml_header = """<?xml version="1.0" encoding="UTF-8"?>
<databrowser>
    <title>Accelerator Simulation</title>
    <update_period>0.1</update_period>
    <scroll_step>1</scroll_step>
    <period>300.0</period>
    <ring_size>5000</ring_size>
    <pvlist>"""

    xml_footer = """
    </pvlist>
</databrowser>"""

    pv_entries = []
    current_axis = 0
    
    # 1. Process Monitor Groups (Shared Axis per group)
    if monitor_groups:
        for group in monitor_groups:
            for pv in group:
                color = tuple(np.random.randint(0, 255, 3))
                pv_entries.append(_make_pv_xml(pv, current_axis, color, dashed=False))
            current_axis += 1

    # 2. Process Control Groups
    if control_CSETs_groups and control_RDs_groups:
        if len(control_CSETs_groups) != len(control_RDs_groups):
            raise ValueError("CSET and RD group lists must be the same length.")
            
        for cset_group, rd_group in zip(control_CSETs_groups, control_RDs_groups):
            if len(cset_group) != len(rd_group):
                raise ValueError("Each CSET subgroup must match its RD subgroup length.")
            
            for cset, rd in zip(cset_group, rd_group):
                # Use the same color for the CSET/RD pair
                color = tuple(np.random.randint(0, 255, 3))
                # CSET: Solid line
                pv_entries.append(_make_pv_xml(cset, current_axis, color, dashed=False))
                # RD: Dashed line, same axis, same color
                pv_entries.append(_make_pv_xml(rd, current_axis, color, dashed=True))
            
            # Increment axis only after the whole subgroup is processed
            current_axis += 1

    # Write file
    full_path = os.path.abspath(output_filename)
    with open(full_path, "w") as f:
        f.write(xml_header + "".join(pv_entries) + xml_footer)
    
    print(f"File generated: {full_path}")
    
    if auto_open:
        # Attempts to open with system default handler
        webbrowser.open(f"file:///{full_path}")

def _make_pv_xml(name, axis, color, dashed=False):
    trace_style = "DASHED" if dashed else "SINGLE_LINE"
    r, g, b = color
    return f"""
        <pv>
            <display_name>{name}</display_name>
            <visible>true</visible>
            <name>{name}</name>
            <axis>{axis}</axis>
            <color><red>{r}</red><green>{g}</green><blue>{b}</blue></color>
            <trace_type>{trace_style}</trace_type>
            <linewidth>{2 if not dashed else 1}</linewidth>
            <line_style>{"DASH" if dashed else "SOLID"}</line_style>
            <point_type>NONE</point_type>
            <ring_size>5000</ring_size>
            <request>OPTIMIZED</request>
        </pv>"""