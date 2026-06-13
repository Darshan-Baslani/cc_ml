import java.io.IOException;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.IntWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

/**
 * MaxTemperature finds the maximum temperature for each year.
 * Input format: Space, tab, or comma separated line: "Year Temperature" or "Year,Temperature"
 * Example input:
 * 1990 32
 * 1990 35
 * 1991 28
 */
public class MaxTemperature {

    // Mapper class: parses (year, temperature) from each line
    public static class TempMapper extends Mapper<Object, Text, Text, IntWritable> {
        private Text year = new Text();
        private IntWritable temperature = new IntWritable();

        @Override
        public void map(Object key, Text value, Context context) throws IOException, InterruptedException {
            String line = value.toString().trim();
            if (line.isEmpty()) {
                return;
            }

            // Split by space, tab, or comma
            String[] tokens = line.split("[,\\s\\t]+");
            if (tokens.length >= 2) {
                try {
                    String yearStr = tokens[0];
                    int tempVal = Integer.parseInt(tokens[1]);
                    
                    year.set(yearStr);
                    temperature.set(tempVal);
                    context.write(year, temperature);
                } catch (NumberFormatException e) {
                    // Ignore lines with malformed temperature values
                    System.err.println("Skipping invalid line: " + line);
                }
            }
        }
    }

    // Reducer class: finds the maximum temperature for each year
    public static class MaxTempReducer extends Reducer<Text, IntWritable, Text, IntWritable> {
        private IntWritable maxTemp = new IntWritable();

        @Override
        public void reduce(Text key, Iterable<IntWritable> values, Context context) throws IOException, InterruptedException {
            int maxValue = Integer.MIN_VALUE;
            for (IntWritable val : values) {
                maxValue = Math.max(maxValue, val.get());
            }
            maxTemp.set(maxValue);
            context.write(key, maxTemp);
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 2) {
            System.err.println("Usage: MaxTemperature <input path> <output path>");
            System.exit(-1);
        }

        Configuration conf = new Configuration();
        Job job = Job.getInstance(conf, "maximum temperature");
        
        job.setJarByClass(MaxTemperature.class);
        job.setMapperClass(TempMapper.class);
        job.setCombinerClass(MaxTempReducer.class); // Local max check optimization
        job.setReducerClass(MaxTempReducer.class);
        
        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(IntWritable.class);
        
        FileInputFormat.addInputPath(job, new Path(args[0]));
        FileOutputFormat.setOutputPath(job, new Path(args[1]));
        
        System.exit(job.waitForCompletion(true) ? 0 : 1);
    }
}
