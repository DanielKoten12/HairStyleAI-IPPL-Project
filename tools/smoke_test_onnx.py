# tools/smoke_test_onnx.py
import onnxruntime as ort, numpy as np, os
m = r"C:\Users\WIN10\Documents\hairstyle-ai\models\face_shape_resnet18.onnx"
sess = ort.InferenceSession(m, providers=["CPUExecutionProvider"])
inp_name = sess.get_inputs()[0].name
x = np.random.rand(1,3,224,224).astype("float32")
y = sess.run(None, {inp_name: x})[0]
print("OK:", y.shape)
