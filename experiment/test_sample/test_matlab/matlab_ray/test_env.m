function env = test_env()
    tic;
    % addpath(genpath('/home/xiangbei/fusion/nuclear'));
    %   初始化环境
    env = my_fusion_environment();
    % LY_present = env.LY(env.H.it-1);


    for i = 1:100
        if ~env.H.dobreak
            env = env.step([0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]');
            state = env.get_state();
        end
    end
    toc;
end