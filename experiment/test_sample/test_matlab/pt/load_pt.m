function output = load_pt(input)
    net = importNetworkFromPyTorch('simple_net.pt');
    
    dlX1 = dlarray(input, 'BC'); 
    
    net = initialize(net, dlX1);
    output = predict(net, dlX1);
    output = extractdata(output);
end