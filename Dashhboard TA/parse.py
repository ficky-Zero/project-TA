import csv,re,glob,os
FILES={"09-Sep MJW-PAL":"/mnt/project/Task_Force_09-Sept-2026_MJW-PAL.csv",
"11-Sep MJW-SMD":"/mnt/project/Task_Force_11-Sept-2026_MJW-SMD.csv",
"16-Sep MJW-PAL":"/mnt/project/Task_Force_16-sept-2026_MJW-PAL-.csv"}
def blocks(path):
    rows=[r[0] if r else '' for r in csv.reader(open(path,encoding='utf-8'))]
    out=[];cur=[];blank=0
    for r in rows:
        if r.strip()=='' and '\x0c' not in r:
            blank+=1
            continue
        newrec = (blank>=2) or ('\x0c' in r)
        if newrec and cur: out.append(cur);cur=[]
        blank=0
        cur.append(r.replace('\x0c',''))
    if cur: out.append(cur)
    return out
if __name__=="__main__":
    for k,p in FILES.items():
        b=blocks(p);print(k,len(b))
        for i,x in enumerate(b[:3]):print(i,x)
