import sys, time, zlib
sys.path.insert(0, sys.argv[1])
from suu.core.vfs import VFS
from suu.core import lzo
print("lzo backend", lzo.BACKEND)
for p in sys.argv[2:]:
    t=time.time()
    try: v=VFS.mount(p)
    except Exception as e: print("FAIL",p,repr(e)); continue
    n=sum(len(a.entries) for a in v.archives)
    print(f"{p}: game={v.game} archives={len(v.archives)} files={n} errors={v.errors[:2]} {time.time()-t:.1f}s")
    for a in v.archives[:20]: print("   ",a.name,a.info.get('layout'),a.info.get('encrypted'),a.info.get('files'),a.prefix)
    # crc check on a sample
    ok=bad=0
    for a in v.archives:
        for e in a.entries[:: max(1,len(a.entries)//40)]:
            if e.real>3_000_000 or e.real<0: continue
            try:
                d=a.read(e)
                assert len(d)==e.real
                if e.crc is not None and e.method and (zlib.crc32(d)&0xffffffff)!=e.crc: bad+=1
                else: ok+=1
            except Exception as ex: bad+=1; print("   ERR",a.name,e.path,repr(ex)[:80])
    print("   sample read ok",ok,"bad",bad, [c.name for c in v.root.sorted_children()][:12])
