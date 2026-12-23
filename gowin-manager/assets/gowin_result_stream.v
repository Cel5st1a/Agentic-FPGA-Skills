// Payload RAM and byte serializer for the single-frame frozen UART protocol.
// Header, sequence, latency and handshakes come from cnn_uart_transport.
module gowin_result_stream #(
    parameter W=24, N=512, INDEX_BITS=$clog2(N)
)(
    input clk, rst_n, start,
    input [W-1:0] write_data, input [INDEX_BITS-1:0] write_index, input write_valid,
    input [7:0] transport_byte, input valid, ready, output [7:0] tx_byte
);
    localparam BYTES=(N*W+7)/8;
    reg [W-1:0] ram[0:N-1];
    reg [INDEX_BITS-1:0] word_index;
    reg [$clog2(W)-1:0] offset;
    reg [$clog2(BYTES+12)-1:0] byte_index;
    reg [W-1:0] low, high;
    wire [INDEX_BITS-1:0] next_index = word_index+1'b1;
    always @(posedge clk) begin
        if (write_valid) ram[write_index] <= write_data;
        low <= ram[word_index];
        high <= word_index == N-1 ? 0 : ram[next_index];
    end
    reg [7:0] payload_byte;
    always @(posedge clk) payload_byte <= {high,low} >> offset;
    wire payload = byte_index >= 10 && byte_index < BYTES+10;
    reg [15:0] crc;
    assign tx_byte = payload ? payload_byte :
                     byte_index == BYTES+10 ? crc[7:0] :
                     byte_index == BYTES+11 ? crc[15:8] : transport_byte;
    function [15:0] update_crc(input [15:0] prior, input [7:0] data);
        integer i;
        reg [15:0] v;
        begin
            v=prior ^ {data,8'h00};
            for(i=0;i<8;i=i+1) v=v[15] ? (v<<1)^16'h1021 : (v<<1);
            update_crc=v;
        end
    endfunction
    always @(posedge clk) begin
        if (!rst_n || start) begin
            word_index<=0; offset<=0; byte_index<=0; crc<=16'hffff;
        end else if (valid && ready) begin
            byte_index<=byte_index+1'b1;
            if (byte_index < BYTES+10) crc<=update_crc(crc,tx_byte);
            if (payload) begin
                if (offset+8 >= W) begin
                    offset<=offset+8-W;
                    word_index<=word_index+1'b1;
                end else offset<=offset+8;
            end
        end
    end
endmodule
