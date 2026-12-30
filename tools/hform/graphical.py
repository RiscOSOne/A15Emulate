# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# SPDX-License-Identifier: CDDL-1.0
"""Build the HForm disc backend against the original 4.00 ARM32 export."""
from pathlib import Path
import hashlib, os, subprocess, sys
root = Path(sys.argv[1]).resolve()
out = Path.cwd()
tree = root/'ro64-c017dba3a'
source = tree/'Sources/Apps/HForm/c/disc.c'
if hashlib.sha256(source.read_bytes()).hexdigest() != '3d1ebe65d8ef4ba3e9e4afbdac97e9e16eb9aae2a1e8c4551c342e45b72e18df':
    raise ValueError('Expected ARM32 c017dba3a disc.c')
s = source.read_text()
def edit(old, new):
    global s
    if s.count(old) != 1:
        raise ValueError(old)
    s = s.replace(old, new)
edit('static char io_error[160];', 'static char io_error[160];\n'+Path(__file__).with_name('filecore.inc').read_text())
edit('while (count) {', '''struct legacy_disc *l=legacy_for(d);
    if (l) {
        if (write) {
            snprintf(io_error,sizeof io_error,"Use Format for a whole FileCore drive");
            return -1;
        }
        while (count) {
            unsigned n=count>65536/d->ss ? 65536/d->ss : count;
            if (legacy_read(l,lba,n,p)) {
                snprintf(io_error,sizeof io_error,"Legacy disc read failed");
                return -1;
            }
            count-=n; lba+=n; p+=n*d->ss;
        }
        return 0;
    }
    while (count) {''')
edit('d->part_id[i] = hf_find_part_id', 'if (!legacy_for(d)) d->part_id[i] = hf_find_part_id')
edit('hf_count = 0;', 'hf_count = 0;\n    memset(legacy,0,sizeof legacy);')
edit('find_boot();', 'scan_legacy();\n    find_boot();')
edit('const char *hf_release(struct hf_dev *d, unsigned part)\n{',
     'const char *hf_release(struct hf_dev *d, unsigned part)\n{\n    if (legacy_for(d)) return "Use Format for a whole FileCore drive";')
(out/'disc.c').write_text(s+'\n'+Path(__file__).with_name('format.inc').read_text())
(out/'overlay.mk').write_text('''include Makefile
$(A64_HF_GEN)/disc.o: '''+str(out)+'''/disc.c | $(A64_APPKIT_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(A64_HF_CFLAGS) -c '''+str(out)+'''/disc.c -o $@
''')
window = tree/'Sources/Apps/HForm/c/hfwin.c'
if hashlib.sha256(window.read_bytes()).hexdigest() != 'dfd7249b2acb83bed2614917b49a708a60cab97092e76ce9258b1b466d51655e':
    raise ValueError('Expected ARM32 c017dba3a hfwin.c')
# Keep action numbers stable. Pack Help into the removed Recovery slot
# for layout, then move its hit rectangle back to the Help index.
w=window.read_text().replace('No discs found: BlockDevices has none.', 'No discs found. Connect a drive and click Rescan.')
w=w.replace('hfl_toolbar(w, tool_sep, HFW_TOOLS, HFW_HELP, tools);', """w[HFW_RECOVERY] = w[HFW_HELP];
    hfl_toolbar(w, tool_sep, HFW_TOOLS-1, HFW_RECOVERY, tools);
    tools[HFW_HELP] = tools[HFW_RECOVERY];
    tools[HFW_RECOVERY] = (struct hfl_box){0};""")
w=w.replace('const struct hfl_box *b = &tools[t];','if (t == HFW_RECOVERY) continue;\n        const struct hfl_box *b = &tools[t];')
assert w.count('if (t == HFW_RECOVERY) continue;')==1
(out/'hfwin.c').write_text(w)
with (out/'overlay.mk').open('a') as mk:
    mk.write(f"""$(A64_HF_GEN)/hfwin.o: {out}/hfwin.c | $(A64_APPKIT_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(A64_HF_CFLAGS) -c {out}/hfwin.c -o $@
""")
ui=tree/'Sources/Apps/HForm/c/hform.c'
if hashlib.sha256(ui.read_bytes()).hexdigest()!='26a57561900e19d7dabe58e52d739e4738b6b1a7b32f3902e73cd4cf5b53e2e9':
    raise ValueError('Unexpected HForm UI')
s=ui.read_text()
edit('static int report(const char *text, int ask)',Path(__file__).with_name('format-ui.inc').read_text()+'\nstatic int report(const char *text, int ask)')
edit('if (hit.index != sel_dev) {','if (hit.index != sel_dev || sel_part || sel_gap != NO_GAP) {')
edit('f.device_read_only = d->read_only;', '''if (hf_native(d))
        return "Select the drive on the left and use Format for whole-disc FileCore. Partition editing needs BlockDevices.";
    f.device_read_only = d->read_only;''')
edit('case FS_FAT:\t\treturn "FAT32";','case FS_FAT:\t\treturn "FAT";')
edit('static void rescan(void)\n{','static void rescan(void)\n{\n    ++scan_generation;')
edit('if (e->read_only)\n\t\t\tbadge','if (hf_native(e)) badge(m->badge,&m->badges,"FileCore",BLUE);\n        else if (e->read_only)\n\t\t\tbadge')
edit('!ro && part;', '''!ro && part;
        if (hf_native(d))
            model.enabled[HFW_FORMAT] = !pending && !sel_part && sel_gap==NO_GAP;''')
edit('ro\n\t\t\t\t ? " Write-protected:', 'hf_native(d) ? " Format creates a whole FileCore disc." : ro\n\t\t\t\t ? " Write-protected:')
edit('if (sel_part == 0) {\n\t\tif (view_of(d)->scheme == PT_NONE)', '''native_target=0;
    if (hf_native(d)) {
        const char *error=hf_native_check(d);
        if (error || hfq_count(&queue,HFQ_ALL) || sel_part || sel_gap!=NO_GAP) {
            report(error?error:"Select the whole drive on the left and finish pending changes first.",0);
            return;
        }
        native_target=d->id;
        native_generation=scan_generation;
        snprintf(text,sizeof text,"Whole drive %s",d->name);
        (void)displayfield_set_value(0,format_id,0,text);
        (void)radiobutton_set_state(0,format_id,3,1);
        fade_gadget(format_id,2,1);
        fade_gadget(format_id,4,1);
        fade_gadget(format_id,7,1);
        fade_gadget(format_id,8,1);
        show_dialogue(format_id);
        return;
    }
    fade_gadget(format_id,4,0);
    fade_gadget(format_id,7,0);
    if (sel_part == 0) {
        if (view_of(d)->scheme == PT_NONE)''')
edit('if (d == NULL || sel_part == 0)\n\t\treturn;\n\tread_name(format_id, 6, name, sizeof name);','''if (native_target) {
        if (!d || d->id!=native_target || native_generation!=scan_generation ||
            !hf_native(d) || sel_part || sel_gap!=NO_GAP || fc!=3 || hfq_count(&queue,HFQ_ALL)) {
            report("Selection changed. Reopen Format.",0);
            return;
        }
        read_name(format_id,6,name,sizeof name);
        char question[244],capacity[24];
        hf_size_text(d->lbas*d->ss,capacity,sizeof capacity);
        snprintf(question,sizeof question,"Erase ALL data on %s (%s, %s)%s and format the whole disc as FileCore %s now? This cannot be undone.",d->name,d->model,capacity,d->t.scheme==PT_MBR?" including the FAT partition":"",name[0]?name:"Disc");
        struct { int number; char text[252]; } warning={0};
        snprintf(warning.text,sizeof warning.text,"%s",question);
        unsigned answer=0;
        if (_swix(Wimp_ReportError,_INR(0,5)|_OUT(1),&warning,0x506,"HForm","!hform",1,"Erase disc",&answer) || answer!=3) return;
        native_target=0;
        (void)toolbox_hide_object(0,format_id);
        (void)_swix(Hourglass_On,0);
        why=hf_native_format(d,name[0]?name:"Disc");
        (void)_swix(Hourglass_Off,0);
        rescan();
        if (why) report(why,0);
        else say("FileCore format complete. All written sectors verified.");
        return;
    }
    if (!d || hf_native(d) || !sel_part) return;
    read_name(format_id, 6, name, sizeof name);''')
(out/'hform.c').write_text(s)
with (out/'overlay.mk').open('a') as mk:
    mk.write(f"""$(A64_HF_GEN)/hform.o: {out}/hform.c | $(A64_APPKIT_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(A64_HF_CFLAGS) -c {out}/hform.c -o $@
""")
env=dict(os.environ,RO64_TREE=str(tree),BUILD_DIR=str(out/'arm32'),TREE_MAKEFILE=str(out/'overlay.mk'),TMPDIR=str(out),PYTHONDONTWRITEBYTECODE='1')
with (out/'compile.log').open('w') as log:
    subprocess.run(['/bin/bash',str(root/'build-hform32.sh')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
