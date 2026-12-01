import re,sys,subprocess,pathlib
root=pathlib.Path(sys.argv[1]);prefix=sys.argv[2]+'.'
bad=[]
for f in subprocess.check_output(['git','-C',str(root),'ls-files','src'],text=True).splitlines():
 if not f.endswith(('.c','.cpp','.hpp','.h')):continue
 p=root/f
 if '/vendor/' in f or 'stb_image' in f:continue
 s=p.read_text(errors='replace')
 for m in re.finditer(r'(?:\.id|[a-z]\w*\.id|#define YAMNET_SOURCE_ID|constexpr char (?:source_id|filter_id|mel_filter_id)\[\])\s*(?:=\s*)?"([^"]+)"',s):
  if not m[1].startswith(prefix):bad.append((f,m[1]))
for f,i in bad:print(f,i)
print('NAMESPACE_CONTRACT',prefix,'failures',len(bad))
sys.exit(bool(bad))
