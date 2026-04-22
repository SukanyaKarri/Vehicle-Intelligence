def insurance_advice(severity,cost):
    if severity=="severe" or cost>10000:
        return "File insurance claim recommended"
    elif severity=="moderate":
        return "consider insurance based on policy"
    else:
        return "Insurance not required"
    
    