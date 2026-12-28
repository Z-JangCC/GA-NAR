def calibrate_intensity_scale(scores_by_scale, scales=(.02,.01,.005,.0025), threshold=.25):
    for i in range(len(scales)-1):
        a,b=scores_by_scale[scales[i]],scores_by_scale[scales[i+1]]; den=a+b
        if den>0 and 2*abs(a-b)/den<=threshold:return scales[i]
    return None
def calibrate_allocation_scale(scores_by_scale, scales=(.02,.01,.005,.0025), threshold=.25): return calibrate_intensity_scale(scores_by_scale,scales,threshold)
