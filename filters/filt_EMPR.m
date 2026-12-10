function out = filt_EMPR(I)
% EMPR: gürültülü uint8 RGB görsel → temizlenmiş uint8 RGB (kanal başına).
% Filtre kodu run_EMPR_levels.m betiğinden değiştirilmeden alındı (betik legacy/matlab/ altında).
    if size(I, 3) == 1
        I = cat(3, I, I, I);
    end
    A = double(I);
    out = zeros(size(I), 'uint8');
    for ch = 1:3
        out(:,:,ch) = empr_filter_channel(A(:,:,ch));
    end
end


function A1 = empr_filter_channel(A1)
    [m, n] = size(A1);

    for i = 1:m
        for j = 1:n
            if A1(i,j) == 255
                A1(i,j) = 0;
            end
        end
    end

    pA = padarray(A1, [3 3], 'symmetric');
    [m, n] = size(A1);

    for i = 1:m
        for j = 1:n
            if A1(i,j) == 0
                if sum(sum(pA(i+2:i+4, j+2:j+4))) ~= 0
                    R1 = pA(i+2:i+4, j+2:j+4);
                    [~, ~, b] = standartiki(R1);
                    c(:,:,1) = b; c(:,:,2) = b; c(:,:,3) = b;
                    [s1, s2, s3] = mysupports(c);
                    [~, f0]       = EMPR0(s1, s2, s3, c);
                    [~, f1, f2, ~] = EMPR1(f0, s1, s2, s3, c);
                    A1(i,j) = median(median(f1) + median(f2)) + f0;

                elseif sum(sum(pA(i+1:i+5, j+1:j+5))) ~= 0
                    R1 = pA(i+1:i+5, j+1:j+5);
                    [~, ~, b] = standartiki(R1);
                    c2(:,:,1) = b; c2(:,:,2) = b; c2(:,:,3) = b;
                    [s1, s2, s3] = mysupports(c2);
                    [~, f0]       = EMPR0(s1, s2, s3, c2);
                    [~, f1, f2, ~] = EMPR1(f0, s1, s2, s3, c2);
                    A1(i,j) = median(median(f1) + median(f2)) + f0;

                elseif sum(sum(pA(i:i+6, j:j+6))) ~= 0
                    R1 = pA(i:i+6, j:j+6);
                    [~, ~, b] = standartiki(R1);
                    c3(:,:,1) = b; c3(:,:,2) = b; c3(:,:,3) = b;
                    [s1, s2, s3] = mysupports(c3);
                    [~, f0]       = EMPR0(s1, s2, s3, c3);
                    [~, f1, f2, ~] = EMPR1(f0, s1, s2, s3, c3);
                    A1(i,j) = median(median(f1) + median(f2)) + f0;
                end
            end
        end
    end

    for kk = 1:3
        pA = padarray(A1, [1 1], 'symmetric');
        [m, n] = size(A1);

        for i = 1:m
            for j = 1:n
                if A1(i,j) == 0
                    if sum(sum(pA(i:i+2, j:j+2))) ~= 0
                        R1 = pA(i:i+2, j:j+2);
                        [~, ~, b] = standartiki(R1);
                        c4(:,:,1) = b; c4(:,:,2) = b; c4(:,:,3) = b;
                        [s1, s2, s3] = mysupports(c4);
                        [~, f0]       = EMPR0(s1, s2, s3, c4);
                        [~, f1, f2, ~] = EMPR1(f0, s1, s2, s3, c4);
                        A1(i,j) = median(median(f1) + median(f2)) + f0;
                    end
                end
            end
        end
    end
end
