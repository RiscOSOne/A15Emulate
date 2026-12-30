# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# SPDX-License-Identifier: CDDL-1.0
"""Stream the clean app seed and verified RISC OS Direct contents into one portable ZIP."""
from disc_contents import excluded, filtered, iris_one
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
import zipfile

def check(ok, detail):
    if not ok:
        raise RuntimeError(detail)

def digest(blob):
    return hashlib.sha256(blob).hexdigest()

def leaf(name, file=False):
    suffix = ''
    if file and re.search(r',[a-fA-F0-9]{3}$', name) and len(name)>4:
        name, suffix = name[:-4], name[-4:]
    reserved = re.fullmatch(r'(CON|AUX|NUL|PRN|CONIN\$|CONOUT\$|COM[0-9]|LPT[0-9])',
                            name.split('.')[0].rstrip(' '), re.I)
    data = name.encode('utf-8')
    out = ''.join('~%02X' % c if (i==0 and reserved or c<32 or c>=127 or
                  c in b'~<>:"/\\|?*' or i+1==len(data) and c in b' .') else chr(c)
                  for i,c in enumerate(data))
    check(out and len(out+suffix)<=255, name)
    return out+suffix

def winname(name, directory):
    parts=name.split('/')
    check(all(x and x not in ('.','..') for x in parts), name)
    return '/'.join(leaf(x,not directory and i==len(parts)-1) for i,x in enumerate(parts))

def arm64(data, subsystem):
    p,=struct.unpack_from('<I',data,60)
    check(struct.unpack_from('<Q',data,p+24+72)[0] >= 16*1024*1024, 'Insufficient ARM64 stack reserve')
    check(data[:2]==b'MZ' and data[p:p+6]==b'PE\0\0\x64\xaa' and
          struct.unpack_from('<H',data,p+24+68)[0]==subsystem,'Wrong Windows architecture or subsystem')

def inputs(resources, guest, evidence, manifest, source):
    seed=resources/'HostFS-Default'
    check((seed/'!Boot/!Run,feb').is_file(),'Missing !Boot')
    check((seed/'Utilities/A15Jobs/!Cores/!Run,feb').is_file(),'Missing MWC tools')
    for f,subsystem in [('A15Emulate.exe',2),('A15Check.exe',3)]:
        p=source/'build/windows-arm64'/f
        arm64(p.read_bytes(),subsystem)
        yield f,p,None
    usb = b'libusb-1.0.dll' in (source/'build/windows-arm64/A15Emulate.exe').read_bytes().lower()
    if usb:
        for f in ('libusb-1.0.dll','libusb-COPYING.txt','libusb-1.0.30.tar.bz2'):
            yield f,source/'build/windows-arm64'/f,None
    for f in ('Readme.txt','Verify.cmd'):
        yield f,(source/'Source/windows'/f).read_bytes().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n'),None
    for f in ('riscos.rom','coreV7-default-cmos.bin'):
        yield f,resources/f,None
    network=evidence/'NetworkStartup'
    yield 'DHCP-LICENSE.txt',network/'DHCP-LICENSE',None
    yield 'CDDL.txt',source/'LICENSE',None
    updates={}
    updates['!Boot/Resources/A15DHCP,ffa']=(network/'A15DHCP,ffa','6c3daa694cdc0d47fc140db868abd303c1f88562f4a0130f4d3825803379b617')
    for f in ('A15Online,feb','A15Lease,ffb'):
        updates['!Boot/Resources/'+f]=(network/f,None)
    updates['!Boot/Choices/Boot/Tasks/ShareFS,feb']=(network/'A15Lease,feb',None)
    dhcp=(network/'leaseChoice,feb').read_bytes()
    trigger=b'IfConfig ev0 up'
    check(dhcp.count(trigger)==1,'Unknown DHCP startup')
    updates['!Boot/Choices/Internet/Startup,feb']=(dhcp.replace(trigger,b'IfThere BootResources:A15DHCP Then RMLoad BootResources:A15DHCP\n'+trigger),None)
    choices = '!Choices' if (seed/'!Choices/Boot/PreDesk').is_dir() else '!Boot/Choices'
    controller = choices + '/Boot/PreDesk/A15USB,ffa'
    if usb:
        updates[controller]=((source/'Source/usb/guest/A15USB,ffa').read_bytes(),None)
    for p in sorted(seed.rglob('*')):
        if not usb and p.relative_to(seed).as_posix()==controller:
            continue
        name=p.relative_to(seed).as_posix()
        if name in updates or p.name=='.DS_Store' or p.name.startswith('._'):
            continue
        yield 'HostFS/'+name,p,None
    for name,(blob,key) in updates.items():
        yield 'HostFS/'+name,blob,key
    direct=guest/'ROdirect'
    count=0
    for p in sorted(direct.rglob('*')):
        if p.is_dir():
            yield 'HostFS/ROdirect/'+p.relative_to(direct).as_posix(),p,None
    for line in manifest.read_text().splitlines():
        name,load,execute,attr,key=json.loads(line)
        original=direct/name
        # The regression desktop suppresses the physical Ethernet probe.
        # Its reset copy is the same original disc file. Verify both by hash.
        if name=='!Boot/Choices/Boot/PreDesk/!EtherDet4,feb' and not original.exists():
            original=direct/'!Boot/Choices/RODirect/Reset/!EtherDet4,feb'
        yield 'HostFS/ROdirect/'+name,original,key
        count+=1
    check(count==33519,'Wrong RISC OS Direct manifest')
    print('Verified',count,'RISC OS Direct files against disc import hashes',flush=True)

def main():
    parser=argparse.ArgumentParser()
    for key in ('resources','guest','evidence','manifest','output'):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    source=Path(__file__).resolve().parent.parent
    allow_one=iris_one(a.resources/'HostFS-Default/Apps/!Iris')
    target=a.output
    tmp=target.with_suffix('.part')
    check(not target.exists() and not tmp.exists(),'Output already exists')
    names=set()
    hashes={}
    escaped=0
    maxlen=0
    try:
        with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for name,p,key in inputs(a.resources,a.guest,a.evidence,a.manifest,source):
                if isinstance(p,Path):
                    check(not p.is_symlink() and p.exists(),str(p))
                directory=isinstance(p,Path) and p.is_dir()
                if excluded(name,allow_one):
                    if key:
                        check(digest(p.read_bytes())==key,'Input changed '+name)
                    continue
                encoded=winname(name,directory)
                escaped+=int(encoded!=name)
                check(encoded.casefold() not in names,'Windows collision '+encoded)
                names.add(encoded.casefold())
                arc='A15Emulate/'+encoded+('/' if directory else '')
                maxlen=max(maxlen,len(arc))
                if directory:
                    z.writestr(arc,b'')
                    continue
                blob=p.read_bytes() if isinstance(p,Path) else p
                sha=digest(blob)
                check(not key or sha==key,'Input changed '+name)
                blob=filtered(name,blob)
                hashes[arc]=digest(blob)
                entry=zipfile.ZipInfo.from_file(p,arc,strict_timestamps=False) if isinstance(p,Path) else zipfile.ZipInfo(arc)
                entry.external_attr=0x20
                entry.create_system=0
                z.writestr(entry,blob,compress_type=zipfile.ZIP_DEFLATED,compresslevel=3)
                if len(hashes)%10000==0:
                    print('Packed',len(hashes),'files',flush=True)
            z.writestr('A15Emulate/SHA256SUMS.txt',''.join(k+'  '+n[11:]+'\r\n' for n,k in hashes.items()))
        print('Readback and hash validation',len(hashes),'files',escaped,'escaped names, longest path',maxlen,flush=True)
        with zipfile.ZipFile(tmp) as z:
            for arc,key in hashes.items():
                check(digest(z.read(arc))==key,'Archive mismatch '+arc)
            check(len(z.namelist())==len(names)+1,'Entry count mismatch')
        tmp.replace(target)
        with target.open('rb') as f:
            sha=hashlib.file_digest(f,'sha256').hexdigest()
        print(target,target.stat().st_size,sha)
        target.with_suffix('.sha256').write_text(sha+'  '+target.name+'\n')
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
if __name__=='__main__':
    main()
