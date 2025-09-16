clear all;

usr_name = 'data_lxb';
alg_path = "/home/"+usr_name+"/fusion/algorithm/nuclear_code";
addpath(alg_path);

meq_path = "/home/"+usr_name+"/fusion/nuclear/meq";
addpath(meq_path);
addpath(fullfile(meq_path, "RL_ENV"));
addpath(fullfile(meq_path, "private_"));


init_env = my_fusion_environment(); 



for i = 500:-1:1
    onnx_path = "/home/"+usr_name+"/fusion/experiment_result/render_fge/onnx_dir/" + i + ".onnx";
    hc_path = "/home/"+usr_name+"/fusion/experiment_result/render_fge/onnx_dir/" + i + "_init_hc.mat";

    if exist(onnx_path, 'file') ~= 2
        continue
    end
    net_init = importNetworkFromONNX (onnx_path);
    inputData = ones(1, 10263); 
    dlX1 = dlarray(inputData, 'BC'); 
     
    net_init = initialize(net_init, dlX1);

    a_list = zeros(0, 8);

    for j = 1:10
        actor = net_init;
        env = init_env;

        obs_dim = 17;
        a_dim = 8;
        history_length = 5;
        history_running = zeros(1, obs_dim + a_dim);
        history_running(1, 1:obs_dim) = env.get_obs();
        mask_running = ones(1, 1);

        hc_length_with_layers = 512*3;
        % h0 = zeros(hc_length_with_layers,1);
        % c0 = zeros(hc_length_with_layers,1);

        hc = load(hc_path);
        hc = hc.tensor;
        h0 = hc(1:hc_length_with_layers)';
        c0 = hc(hc_length_with_layers+1:hc_length_with_layers+hc_length_with_layers)';


        while 1
            state = env.get_state();
            obs = env.get_obs();
            noise = randn(8, 1);
            
            his_temp = zeros(history_length*(obs_dim + a_dim), 1);
            his_temp(1:length(history_running(:))) = reshape(history_running', [], 1);
            his_temp = [obs; his_temp];

            mask_temp = zeros(history_length, 1);
            mask_temp(1:length(mask_running(:))) = mask_running(:);

            data = [state; noise; his_temp; mask_temp; h0; c0]; 
            
            output = predict(actor, dlarray(data', 'BC'));
            output = extractdata(output');
            action = output(1:a_dim);
            h0 = output(a_dim+1:a_dim+hc_length_with_layers);
            c0 = output(a_dim+hc_length_with_layers+1:a_dim+hc_length_with_layers+hc_length_with_layers);

            env = env.step(action);
            a_list = [a_list; action'];

            done = env.H.dobreak;

            history_running = [history_running; obs', action'];
            mask_running = [mask_running; 1];

            if size(history_running, 1) > history_length
                history_running = history_running(2:end, :);
                mask_running = mask_running(2:end, :);
            end


            if done
                LY_list = env.LY(2:env.H.it-2);

                for k = 1:length(LY_list)
                    LY_list(k).action = squeeze(a_list(k, :)); % 去除单一维度，变成 1x8
                end

                env.meq_render;
                close;
                old_name = "/home/"+usr_name+"/fusion/experiment/render_fge/anamak_2_0.0000.avi";
                new_name = sprintf("/home/"+usr_name+"/fusion/experiment_result/render_fge/save_avi/%d_%d.avi", i, j);
                movefile(old_name, new_name);
                break
            end
        end
        
        data_name = sprintf("/home/"+usr_name+"/fusion/experiment_result/render_fge/save_data/%d_%d.mat", i, j);
        save(data_name, 'LY_list', '-v7.3');
    end   

    rmdir(sprintf("/home/"+usr_name+"/fusion/experiment/render_fge/+x%d",i), 's');
end