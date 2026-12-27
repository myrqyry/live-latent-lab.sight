#!/usr/bin/env python3
"""Exercise the real Sight adapter against isolated simulated TLS peers.

The synthetic pixels check transport and state only, not actual model parity.
"""
import hashlib
import json
from pathlib import Path
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading

MAGIC=0x534e5231
TOKEN=bytes.fromhex("42"*32)
REQUEST=struct.Struct("!IIQI32s")
RESPONSE=struct.Struct("!IIQI")
FRAME=struct.Struct("!III32s")
RESULT=struct.Struct("!IIQ")


def exact(conn,n):
    chunks=bytearray()
    while len(chunks)<n:
        data=conn.recv(n-len(chunks))
        if not data:raise EOFError
        chunks.extend(data)
    return bytes(chunks)


def test(exe,openssl,mode):
    with tempfile.TemporaryDirectory() as path:
        root=Path(path)
        cert,key,model,pairing=[root/f for f in ("cert.pem","key.pem","model.onnx","pairing")]
        model.write_bytes(b"fixture identity only")
        digest=hashlib.sha256(model.read_bytes()).digest()
        subprocess.run([openssl,"req","-x509","-newkey","ec","-pkeyopt","ec_paramgen_curve:prime256v1",
                        "-nodes","-days","1","-subj","/CN=Sight Test","-keyout",str(key),"-out",str(cert)],
                       check=True,capture_output=True)
        ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);ctx.load_cert_chain(cert,key)
        listener=socket.socket();listener.bind(("127.0.0.1",0));listener.listen();listener.settimeout(.2)
        port=listener.getsockname()[1]
        pin=hashlib.sha256(ssl.PEM_cert_to_DER_cert(cert.read_text())).hexdigest()
        pairing.write_text(f"SNR1:127.0.0.1:{port}:{pin}:{TOKEN.hex()}")
        pairing.chmod(0o600)
        stop=threading.Event();errors=[];requests=[];connections=[]
        persistent=mode!="legacy"
        def serve():
            try:
                while not stop.is_set():
                    try:raw,_=listener.accept()
                    except socket.timeout:continue
                    connections.append(1)
                    with ctx.wrap_socket(raw,server_side=True) as conn:
                        conn.settimeout(3)
                        while True:
                            try:magic,op,seq,size,token=REQUEST.unpack(exact(conn,REQUEST.size))
                            except EOFError:break
                            assert magic==MAGIC and token==TOKEN
                            body=exact(conn,size);requests.append(op)
                            status=0
                            if op==1:
                                assert not body
                                payload=json.dumps(dict(protocol=1,task="sight.teed.rgb8.v1",
                                    model_sha256=(bytes(32) if mode=="mismatch" else digest).hex(),
                                    provider="CPU",max_side=512,completed=0,thermal=0,
                                    local_transport=int(persistent),tensor_v2=int(persistent))).encode()
                            else:
                                if persistent:
                                    assert op==0x80000002 and 1<=struct.unpack("!I",body[:4])[0]<=2000
                                    body=body[4:]
                                else:assert op==2
                                assert body==FRAME.pack(8,8,0,digest)+bytes(192)
                                if mode=="retry" and requests.count(0x80000002)==1:
                                    status=3;payload=b"Busy"
                                else:payload=RESULT.pack(8,8,15)+bytes(range(64))
                            conn.sendall(RESPONSE.pack(MAGIC,status,seq,len(payload))+payload)
                            if not persistent or status:break
            except Exception as exc:
                if not stop.is_set():errors.append(exc)
            finally:listener.close()
        thread=threading.Thread(target=serve,daemon=True);thread.start()
        try:run=subprocess.run([exe,str(pairing),str(model),mode],capture_output=True,text=True,timeout=15)
        finally:stop.set();thread.join(4)
        assert not thread.is_alive(),"TLS peer did not stop"
        assert not errors,errors
        assert run.returncode==0,(mode,run.returncode,run.stdout,run.stderr)
        edge=0x80000002
        expected={"legacy":([1,2,2],3),"persistent":([1,edge,edge],1),
                  "mismatch":([1],1),"retry":([1,edge,1,edge,edge],2)}
        assert (requests,len(connections))==expected[mode],(mode,requests,len(connections))
        print(f"{mode}: {len(requests)} requests on {len(connections)} pinned TLS connections PASS")


if __name__=="__main__":
    for mode in ("legacy","persistent","mismatch","retry"):
        test(sys.argv[1],sys.argv[2],mode)
