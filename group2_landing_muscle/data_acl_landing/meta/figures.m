clear 
close all 

%Specify the directory including joint angles 
cd 'N:\Data\2024_data_paper_Maite\Figshare\Kinematic_data\Joint_angles'

%load the jump of interest 
load SLH.mat 

%Angle_location
% pelvis= [2:4]; 1= pelvis_list, %2= pelvis_tilt,  3= pelvis_rotation
% hip_angle_right= [8:10];  %8=  flexion, 9= adduction, 10=rotation
% knee_angle_right= [11:13]; %11 =  flexion, 12= adduction, 13=rotation 
% ankle_angle_right= [15];  
% hip_angle_left= [18:20];  %18=  flexion, 19= adduction, 20=rotation
% knee_angle_left= [21:23]; %21 =  flexion, 22= adduction, 23=rotation 
% ankle_angle_left= [25]; 
% trunk=  [28:30]; %28= lumbar_extension, 29= lumbar_bending, 30= lumbar_rotation 

%Subject number 
subs = [1]; %[1,2,3,4,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44]; %[1,2,3,4,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44]; %[1,2,3,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,31,32,33,34,36,37,39,41,42,43];  %[1,2,3,4,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44]; ; % Special subs (wo trials fehlen) :39, 40, 44 
nr_subs = length(subs);
samples_100ms = 25; %100 ms of 250 Hz

%left limb 
for i_sub = 1:nr_subs
    for i_rep = 1:(length (SLH{1, i_sub}.SLH.sub_data))
    
    %chose the left angles of interest from above "anlge location" 
    waveform_angle_left = SLH{i_sub, 1}.SLH.sub_data(i_rep).Joint_Angles(:,21:23); %change angle location here
    ic_index_l = SLH{i_sub, 1}.SLH.sub_data(i_rep).IC;
    start_idx_l = max(ic_index_l - samples_100ms, 1);
    end_idx_l= min(ic_index_l + samples_100ms, size(waveform_angle_left, 1));

    % Cutted angles for figures 
    SLH{i_sub, 1}.SLH.sub_data(i_rep).waveform_knee_cut = waveform_angle_left(start_idx_l:end_idx_l, :);
    SLH{i_sub, 1}.SLH.sub_data(i_rep).time_window_l = ((start_idx_l:end_idx_l) - ic_index_l) / 250;  % in Sekunden, 0 = IC
    
    end 
end 


%right leg 
for i_sub = 1:nr_subs
    for i_rep = 1:(length (SLH{1, i_sub}.SLH.sub_data  ))
        
    %chose the right angles of interest from above "anlge location" 
    waveform_angle_right = SLH{i_sub, 2}.SLH.sub_data(i_rep).Joint_Angles(:,11:13); %change angle location here
    ic_index_r = SLH{i_sub, 2}.SLH.sub_data(i_rep).IC;
    start_idx_r= max(ic_index_r - samples_100ms, 1);
    end_idx_r = min(ic_index_r + samples_100ms, size(waveform_angle_right, 1));

    %Cutted angles for figures 
    SLH{i_sub, 2}.SLH.sub_data(i_rep).waveform_knee_cut = waveform_angle_right(start_idx_r:end_idx_r, :);
    SLH{i_sub, 2}.SLH.sub_data(i_rep).time_window_r = ((start_idx_r:end_idx_r) - ic_index_r) / 250;  % in Sekunden, 0 = IC
    end 
end 

%% Figures 

figure;
hold on

% Farben definieren (gleiche für links und rechts)
colors = ["blue", "blue", "blue", "red", "red", "red"];
linestyles_left = repmat({"--"}, 1, 6);  % left leg dashed 
linestyles_right = repmat({"-"}, 1, 6);  % right leg solid

% LEFT LEG (row 1, dashed)
for i_rep = 1:6
    time_l = SLH{1,1}.SLH.sub_data(i_rep).time_window_l;
    wave_l = SLH{1,1}.SLH.sub_data(i_rep).waveform_knee_cut(:,1); %define the angle of interes 1,2 or 3 

    plot(time_l, wave_l, ...
         'Color', colors(i_rep), ...
         'LineStyle', linestyles_left{i_rep}, ...
         'LineWidth', 1.5, ... 
         'DisplayName', ['L Rep ' num2str(i_rep)]);
end


% RIGHT LEG (row 2, solid)
for i_rep = 1:6
    time_r = SLH{1,2}.SLH.sub_data(i_rep).time_window_r;
    wave_r = SLH{1,2}.SLH.sub_data(i_rep).waveform_knee_cut(:,1); %define the angle of interes 1,2 or 3 

    plot(time_r, wave_r, ...
         'Color', colors(i_rep), ...
         'LineStyle', linestyles_right{i_rep}, ...
          'LineWidth', 1.5, ... 
         'DisplayName', ['R Rep ' num2str(i_rep)]);
end

% vertical black line at inital contact - IC = 0
xline(0, 'k-', 'LineWidth', 2, 'DisplayName', 'IC = 0 s');

%Labels 
xlabel('time (s)', 'FontSize', 14);
ylabel('knee flexion angle (°)', 'FontSize', 14); %name needs to be changed according to the angle of interest 
xticks([-0.1 -0.05 0 0.05 0.1]);
xticklabels({'-0.1', '-0.05', 'IC', '0.05', '0.1'});
yticks([0 20 40 60]); %need to be changed according to the ROM of the angle 
set(gca, 'FontSize', 12);