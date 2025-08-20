import os
import numpy as np

from keras import backend as K
from keras.utils.layer_utils import convert_all_kernels_in_model


K.set_image_data_format("channels_first")
theano_model = None  

K.set_image_data_format("channels_last")
tensorflow_model = None  


weight_files = [""]



def reorder_dense_weights(weights, conv_filters, rows_per_dense):
    shuffled = np.zeros(weights.shape)
    offset = 0
    for i in range(weights.shape[0]):
        if i > 0 and i % conv_filters == 0:
            offset += 1
        new_idx = (i % conv_filters) * rows_per_dense + offset
        shuffled[i] = weights[new_idx]
        print(f"Reordering row {i} -> {new_idx}")
    return shuffled


output_dirs = [
    "theano-kernels-channels-first/",
    "tensorflow-kernels-channels-first/",
    "theano-kernels-channels-last/"
]
for d in output_dirs:
    os.makedirs(d, exist_ok=True)


# -------------------------------------------------------------------
# Conversion: TF kernels + TF format  -> Theano kernels + TF format
# -------------------------------------------------------------------
K.set_image_data_format("channels_first")
for fname in weight_files:
    tensorflow_model.load_weights(fname)
    convert_all_kernels_in_model(tensorflow_model)
    out_path = f"theano-kernels-channels-last/{fname}"
    tensorflow_model.save_weights(out_path, overwrite=True)
    print(f"[✓] Saved {out_path}")


# -------------------------------------------------------------------
# Conversion: TF kernels + TF format  -> Theano kernels + Theano format
# -------------------------------------------------------------------
K.set_image_data_format("channels_last")
for fname in weight_files:
    tensorflow_model.load_weights(fname)
    convert_all_kernels_in_model(tensorflow_model)

    conv_filters = 0
    first_dense_seen = False

    for idx, layer in enumerate(tensorflow_model.layers):
        lname = layer.__class__.__name__

        if lname in ["Conv1D", "Conv2D", "Conv3D",
                     "AtrousConvolution1D", "AtrousConvolution2D",
                     "Conv2DTranspose", "SeparableConv2D", "DepthwiseConv2D"]:
            w = layer.get_weights()
            w[0] = w[0].transpose((3, 2, 0, 1))  # convert kernel ordering
            theano_model.layers[idx].set_weights(w)
            conv_filters = layer.filters if hasattr(layer, "filters") else layer.nb_filter
            print(f"Converted conv layer {idx+1}: {layer.name}")

        elif lname == "Dense" and not first_dense_seen:
            w = layer.get_weights()
            rows_per_dense = w[0].shape[0] // conv_filters
            w[0] = reorder_dense_weights(w[0], conv_filters, rows_per_dense)
            theano_model.layers[idx].set_weights(w)
            first_dense_seen = True
            print(f"Shuffled dense weights {idx+1}: {layer.name}")

        else:
            theano_model.layers[idx].set_weights(layer.get_weights())
            print(f"Copied layer {idx+1}: {layer.name}")

    out_path = f"theano-kernels-channels-first/{fname}"
    theano_model.save_weights(out_path, overwrite=True)
    print(f"[✓] Saved {out_path}")


# -------------------------------------------------------------------
# Conversion: TF kernels + TF format -> TF kernels + Theano format
# -------------------------------------------------------------------
for fname in weight_files:
    tensorflow_model.load_weights(fname)

    for idx, layer in enumerate(tensorflow_model.layers):
        lname = layer.__class__.__name__

        if lname in ["Conv1D", "Conv2D", "Conv3D",
                     "AtrousConvolution1D", "AtrousConvolution2D",
                     "Conv2DTranspose", "SeparableConv2D", "DepthwiseConv2D"]:
            w = layer.get_weights()
            w[0] = w[0].transpose((3, 2, 0, 1))
            theano_model.layers[idx].set_weights(w)
        else:
            theano_model.layers[idx].set_weights(layer.get_weights())

        print(f"Adjusted {idx+1}: {layer.name}")

    out_path = f"tensorflow-kernels-channels-first/{fname}"
    theano_model.save_weights(out_path, overwrite=True)
    print(f"[✓] Saved {out_path}")
