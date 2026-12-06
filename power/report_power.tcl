# Power of the laid-out chip from recorded activity.   Run with:   openroad -no_splash -exit power/report_power.tcl
# Environment:  FINAL = the layout's final/ folder,  STDLIB = standard-cell library (typical corner),
#               VCD = activity file,  SCOPE = instance path in the VCD
set F $::env(FINAL)
read_liberty $::env(STDLIB)
read_db [lindex [glob $F/odb/*.odb] 0]
read_sdc $F/sdc/boundkv_axi.sdc
read_spef $F/spef/nom/boundkv_axi.nom.spef

puts "=== DEFAULT ACTIVITY ==="
report_power

puts "=== WITH VCD ==="
read_vcd -scope $::env(SCOPE) $::env(VCD)
catch { report_activity_annotation }
report_power
