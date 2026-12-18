"""Write the fixed modal graph as ONNX without a training-framework dependency."""
import numpy as np
from .modal_net import ONNX, load
from .spectral import basis


# Only the varint and length-delimited fields of the ONNX protobuf are needed.
def varint(n):
    buf = bytearray()
    while n >= 128:
        buf.append(128 | (n & 127))
        n >>= 7
    return bytes(buf)+bytes([n])


def field(key,value):
    if isinstance(value,int):
        return varint(key*8)+varint(value)
    if isinstance(value,str):
        value = value.encode()
    return varint(key*8+2)+varint(len(value))+value


def tensor(name,value):
    a = np.asarray(value,dtype="<f4")
    return (b"".join(field(1,d) for d in a.shape)+field(2,1)
            +field(8,name)+field(9,a.tobytes()))


def info(name,dims):
    shape = b"".join(field(1,field(2,d) if isinstance(d,str) else field(1,d)) for d in dims)
    return field(1,name)+field(2,field(1,field(1,1)+field(2,shape)))


def build(model):
    n = len(basis)
    dims = ["batch",n,n]
    constants = dict(w=[model["w"]],b=model["b"],v=np.array(model["v"])[:,None],
                     bias=[model["bias"]],basis=basis)
    graph = field(2,"ThermalLab")
    for name,value in constants.items():
        graph += field(5,tensor(name,value))
    graph += field(11,info("z",dims+[1]))+field(11,info("modes",dims))
    graph += field(12,info("rise",dims))
    for op,inputs,out in [
        ("MatMul",["z","w"],"linear"),("Add",["linear","b"],"shift"),
        ("Tanh",["shift"],"hidden"),("MatMul",["hidden","v"],"readout"),
        ("Add",["readout","bias"],"gain4"),("Squeeze",["gain4"],"gain"),
        ("Mul",["modes","gain"],"filtered"),("MatMul",["basis","filtered"],"left"),
        ("MatMul",["left","basis"],"rise")]:
        node = b"".join(field(1,i) for i in inputs)+field(2,out)+field(4,op)
        if op=="Squeeze":
            # Opset 12 takes axes as an INTS attribute. Keep the batch dimension.
            node += field(5,field(1,"axes")+field(8,3)+field(20,7))
        graph += field(1,node)
    return field(1,7)+field(2,"Thermal Lab")+field(7,graph)+field(8,field(2,12))


if __name__ == "__main__":
    ONNX.write_bytes(build(load()))
