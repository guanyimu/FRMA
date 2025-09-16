% 指定 ONNX 文件路径
onnx_file_path = 'actor_net.onnx';
net = importNetworkFromONNX ('actor_net.onnx');


% 准备输入数据 (假设网络期望输入为 1x10 向量)
inputData = ones(1, 5219);  % 生成随机输入
dlX1 = dlarray(inputData, 'BC'); 
    
net = initialize(net, dlX1);
output = predict(net, dlX1);
output = extractdata(output);

disp(output);

